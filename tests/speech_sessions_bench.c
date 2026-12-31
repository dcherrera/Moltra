/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_sessions_bench.c
 * @brief  N listeners at once against POST /v1/audio/speech: each round starts N streaming requests at the same
 *         instant (pcm, stream_format audio, low_latency), plays each reply in simulated real time and reports per
 *         request the time to first audio, the gaps (the player running dry), wall time and audio length.
 * @status None
 * @issues None
 * @todo   None
 *
 * Usage: speech_sessions_bench --host H --port P --lines FILE [--speakers N] [--rounds R] [--model M] [--seed S]
 *   FILE: one line per request, "id<TAB>text" (or bare text). Round r, speaker i reads line (r * N + i) % lines,
 *   with voice i of af_heart, am_adam, bf_emma, am_michael, af_bella, bm_george, af_nicole, am_eric.
 * Output: one JSON row per request on stdout, then a summary row (ttfa p50 / p95 / max, gaps, RTF p50 / p95).
 * Plain sockets, IPv4, no engine code. Threads: N (at most 8), joined each round.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_SPEAKERS 8
#define MAX_LINES 512
#define RATE 24000.0
#define GAP_MIN_S 0.010   /* a dry spell shorter than this is not a gap (player buffer) */

static const char *k_voices[MAX_SPEAKERS] = { "af_heart", "am_adam", "bf_emma", "am_michael",
                                              "af_bella", "bm_george", "af_nicole", "am_eric" };

typedef struct {
    char id[32];
    char *text;
} line;

typedef struct {
    const char *host, *model;
    int port;
    unsigned long long seed;
    /* this request */
    int round, speaker;
    const line *ln;
    /* start barrier */
    pthread_mutex_t *mu;
    pthread_cond_t *cv;
    int *ready, n;
    /* results */
    int status;
    double ttfa, wall, audio, gap_s;
    int gaps;
    char err[96];
} req;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int dial(const char *host, int port)
{
    struct addrinfo hints = { 0 }, *res = NULL;
    char ps[16];
    int fd = -1;

    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(ps, sizeof(ps), "%d", port);
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res)
        return -1;
    fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd >= 0 && connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

/* JSON string body of s into out (cap bytes); 0, or -1 when it does not fit. */
static int json_escape(const char *s, char *out, size_t cap)
{
    size_t o = 0;

    for (; *s; s++) {
        const char *esc = *s == '"' ? "\\\"" : *s == '\\' ? "\\\\" : *s == '\n' ? "\\n" : *s == '\t' ? "\\t" : NULL;
        size_t need = esc ? strlen(esc) : 1;
        if (o + need + 1 > cap)
            return -1;
        if (esc) {
            memcpy(out + o, esc, need);
            o += need;
        } else if ((unsigned char)*s >= 0x20) {
            out[o++] = *s;
        }
    }
    out[o] = '\0';
    return 0;
}

/* A buffered reader over the socket. */
typedef struct {
    int fd;
    char buf[65536];
    size_t a, z;
} rd;

static int rd_fill(rd *r)
{
    if (r->a < r->z)
        return 1;
    ssize_t got = read(r->fd, r->buf, sizeof(r->buf));
    if (got <= 0)
        return 0;
    r->a = 0;
    r->z = (size_t)got;
    return 1;
}

/* One line (CRLF stripped) into out; 0 at the end of the stream. */
static int rd_line(rd *r, char *out, size_t cap)
{
    size_t o = 0;

    while (rd_fill(r)) {
        char c = r->buf[r->a++];
        if (c == '\n') {
            if (o && out[o - 1] == '\r')
                o--;
            out[o] = '\0';
            return 1;
        }
        if (o + 1 < cap)
            out[o++] = c;
    }
    return 0;
}

/* The player: d seconds of audio arrived at time t. */
static void play(req *q, double *play_end, double t, double d)
{
    if (*play_end > 0 && t > *play_end) {
        double dry = t - *play_end;
        if (dry >= GAP_MIN_S) {
            q->gaps++;
            q->gap_s += dry;
        }
        *play_end = t;
    }
    if (*play_end == 0)
        *play_end = t;
    *play_end += d;
}

static void run_req(req *q)
{
    char text[8192], body[9000], head[512], ln[1024];
    double t0, play_end = 0;
    size_t bytes = 0;
    int carry = 0;   /* a pcm sample split across two chunks */
    rd r = { .fd = -1 };

    if (json_escape(q->ln->text, text, sizeof(text)) != 0) {
        snprintf(q->err, sizeof(q->err), "line too long");
        return;
    }
    int bl = snprintf(body, sizeof(body),
                      "{\"model\":\"%s\",\"input\":\"%s\",\"voice\":\"%s\",\"response_format\":\"pcm\","
                      "\"stream_format\":\"audio\",\"low_latency\":true,\"seed\":%llu}",
                      q->model, text, k_voices[q->speaker], q->seed + (unsigned long long)(q->round * 16 + q->speaker));
    int hl = snprintf(head, sizeof(head),
                      "POST /v1/audio/speech HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
                      "Content-Length: %d\r\nConnection: close\r\n\r\n", q->host, q->port, bl);
    t0 = now_s();
    if ((r.fd = dial(q->host, q->port)) < 0) {
        snprintf(q->err, sizeof(q->err), "connect: %s", strerror(errno));
        return;
    }
    if (write(r.fd, head, (size_t)hl) != hl || write(r.fd, body, (size_t)bl) != bl) {
        snprintf(q->err, sizeof(q->err), "send failed");
        goto out;
    }
    if (!rd_line(&r, ln, sizeof(ln)) || sscanf(ln, "HTTP/1.1 %d", &q->status) != 1) {
        snprintf(q->err, sizeof(q->err), "no status line");
        goto out;
    }
    int chunked = 0;
    while (rd_line(&r, ln, sizeof(ln)) && ln[0])
        chunked |= strstr(ln, "chunked") != NULL;
    if (q->status != 200 || !chunked) {
        snprintf(q->err, sizeof(q->err), "status %d%s", q->status, chunked ? "" : ", not chunked");
        goto out;
    }
    for (;;) {
        if (!rd_line(&r, ln, sizeof(ln)))
            break;
        size_t left = strtoul(ln, NULL, 16);
        if (left == 0)
            break;
        double t = 0;
        size_t got = 0;
        while (left > 0 && rd_fill(&r)) {
            size_t take = r.z - r.a < left ? r.z - r.a : left;
            r.a += take;
            left -= take;
            got += take;
        }
        t = now_s();
        if (got > 0 && q->ttfa == 0)
            q->ttfa = t - t0;
        size_t samples = (got + (size_t)carry) / 2;
        carry = (int)((got + (size_t)carry) % 2);
        bytes += got;
        play(q, &play_end, t, (double)samples / RATE);
        rd_line(&r, ln, sizeof(ln));   /* the CRLF after the chunk */
    }
    q->wall = now_s() - t0;
    q->audio = (double)(bytes / 2) / RATE;
out:
    close(r.fd);
}

static void *speaker(void *arg)
{
    req *q = arg;

    pthread_mutex_lock(q->mu);
    (*q->ready)++;
    pthread_cond_broadcast(q->cv);
    while (*q->ready < q->n)
        pthread_cond_wait(q->cv, q->mu);
    pthread_mutex_unlock(q->mu);
    run_req(q);
    return NULL;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double pct(double *v, int n, double p)
{
    if (n == 0)
        return 0;
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    int i = (int)(p * (n - 1) + 0.5);
    return v[i];
}

static int read_lines(const char *path, line *out)
{
    FILE *f = fopen(path, "r");
    char buf[8192];
    int n = 0;

    if (!f)
        return -1;
    while (n < MAX_LINES && fgets(buf, sizeof(buf), f)) {
        buf[strcspn(buf, "\r\n")] = '\0';
        if (!buf[0])
            continue;
        char *tab = strchr(buf, '\t'), *text = tab ? tab + 1 : buf;
        if (tab)
            *tab = '\0';
        snprintf(out[n].id, sizeof(out[n].id), "%s", tab ? buf : "");
        if (!(out[n].text = strdup(text)))
            break;
        n++;
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv)
{
    const char *host = "127.0.0.1", *lines_path = NULL, *model = "kokoro";
    int port = 0, n = 1, rounds = 1;
    unsigned long long seed = 1;
    static line lines[MAX_LINES];

    for (int i = 1; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--host")) host = v;
        else if (!strcmp(a, "--port")) port = atoi(v);
        else if (!strcmp(a, "--lines")) lines_path = v;
        else if (!strcmp(a, "--speakers")) n = atoi(v);
        else if (!strcmp(a, "--rounds")) rounds = atoi(v);
        else if (!strcmp(a, "--model")) model = v;
        else if (!strcmp(a, "--seed")) seed = strtoull(v, NULL, 10);
        else { fprintf(stderr, "unknown argument %s\n", a); return 2; }
    }
    int nl = lines_path ? read_lines(lines_path, lines) : -1;
    if (port <= 0 || nl <= 0 || n < 1 || n > MAX_SPEAKERS || rounds < 1 || rounds > 1000) {
        fprintf(stderr, "usage: speech_sessions_bench --port P --lines FILE [--host H] [--speakers 1-%d] "
                        "[--rounds R] [--model M] [--seed S]\n", MAX_SPEAKERS);
        return 2;
    }
    double *ttfa = calloc((size_t)rounds * n, sizeof(double)), *rtf = calloc((size_t)rounds * n, sizeof(double));
    int done = 0, failed = 0, gaps = 0;
    double gap_s = 0, audio = 0;

    if (!ttfa || !rtf)
        return 1;
    for (int r = 0; r < rounds; r++) {
        pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
        pthread_t th[MAX_SPEAKERS];
        req q[MAX_SPEAKERS];
        int ready = 0, started = 0;

        for (int i = 0; i < n; i++)
            q[i] = (req){ .host = host, .model = model, .port = port, .seed = seed, .round = r, .speaker = i,
                          .ln = &lines[(r * n + i) % nl], .mu = &mu, .cv = &cv, .ready = &ready, .n = n };
        for (int i = 0; i < n; i++) {
            if (pthread_create(&th[i], NULL, speaker, &q[i]) != 0)
                break;
            started++;
        }
        if (started < n) {   /* the others would wait at the barrier forever: let them go */
            pthread_mutex_lock(&mu);
            ready = n;
            pthread_cond_broadcast(&cv);
            pthread_mutex_unlock(&mu);
        }
        for (int i = 0; i < started; i++)
            pthread_join(th[i], NULL);
        for (int i = 0; i < n; i++) {
            int ok = i < started && !q[i].err[0] && q[i].audio > 0;
            printf("{\"round\":%d,\"speaker\":%d,\"line\":\"%s\",\"chars\":%zu,\"voice\":\"%s\",\"ok\":%s,"
                   "\"ttfa_s\":%.4f,\"wall_s\":%.4f,\"audio_s\":%.3f,\"gaps\":%d,\"gap_s\":%.4f,\"err\":\"%s\"}\n",
                   r, i, q[i].ln->id, strlen(q[i].ln->text), k_voices[i], ok ? "true" : "false", q[i].ttfa, q[i].wall,
                   q[i].audio, q[i].gaps, q[i].gap_s, i < started ? q[i].err : "not started");
            if (!ok) {
                failed++;
                continue;
            }
            ttfa[done] = q[i].ttfa;
            rtf[done] = q[i].wall / q[i].audio;
            gaps += q[i].gaps;
            gap_s += q[i].gap_s;
            audio += q[i].audio;
            done++;
        }
        fflush(stdout);
    }
    double t50 = pct(ttfa, done, 0.5), t95 = pct(ttfa, done, 0.95), tmax = done ? ttfa[done - 1] : 0;
    printf("{\"summary\":true,\"speakers\":%d,\"requests\":%d,\"failed\":%d,\"ttfa_p50\":%.4f,\"ttfa_p95\":%.4f,"
           "\"ttfa_max\":%.4f,\"gaps\":%d,\"gap_s\":%.4f,\"audio_s\":%.2f,\"rtf_p50\":%.4f,\"rtf_p95\":%.4f}\n",
           n, done, failed, t50, t95, tmax, gaps, gap_s, audio, pct(rtf, done, 0.5), pct(rtf, done, 0.95));
    for (int i = 0; i < nl; i++)
        free(lines[i].text);
    free(ttfa);
    free(rtf);
    return failed ? 1 : 0;
}
