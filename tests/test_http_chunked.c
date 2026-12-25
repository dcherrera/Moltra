/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_http_chunked.c — request bodies in hs_read_request (socketpair, threads only):
 *   A. chunked: one chunk, several, odd sizes, hex case, extensions, trailers, an
 *      empty body, a body sent one byte at a time;
 *   B. a 65 MiB + odd chunked body under the default cap, byte for byte;
 *   C. the cap: a body exactly at it, one byte over (413), and a chunk that declares
 *      more than the cap is refused before any of its data is sent;
 *   D. malformed chunking -> 400 (bad hex, missing CRLF after data, bare LF, an
 *      overlong size line, a trailer without a colon); "gzip, chunked" -> 501,
 *      "chunked, gzip" -> 400;
 *   E. a client that stops mid-body (chunked and Content-Length) -> 408 inside the
 *      read timeout, never a stuck read; one that hangs up -> no answer;
 *   F. Expect: 100-continue on a chunked upload gets the interim 100;
 *   G. Content-Length paths unchanged: a body, 0, over the cap -> 413, Transfer-Encoding
 *      wins over Content-Length, header-like body bytes are not read as headers;
 *   H. the cap and timeout settings: --max-body-mb parse, MOLTRA_MAX_BODY_MB.
 */

#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "../src/serve/http_body.h"
#include "../src/serve/http_server.h"

static int g_failed = 0, g_checks = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } \
} while (0)

#define MIB ((size_t)1 << 20)

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

/* What the client side of a socketpair sends: pieces written in order, each
 * after delay_us; then it waits stall_ms (if any) and hangs up its write side. */
typedef struct {
    int         fd;
    const char *head;        /* request line + headers, incl. the blank line */
    const char *raw;         /* raw bytes after the head (framing written by hand) */
    size_t      raw_len;
    size_t      body_len;    /* else: a patterned body, sent as chunks of chunk_len */
    size_t      chunk_len;
    int         byte_at_a_time;
    int         stall_ms;    /* after sending, keep the socket open this long */
    int         no_final;    /* chunked body without the last chunk */
    double      reply_secs;  /* during the stall: when the server's answer arrived (0 = none) */
} client_job;

static unsigned char pattern(size_t i) { return (unsigned char)(i * 31u + 7u); }

static int send_all(int fd, const void *p, size_t n)
{
    const char *c = p;
    while (n > 0) {
        ssize_t w = write(fd, c, n);
        if (w <= 0) return -1;
        c += w;
        n -= (size_t)w;
    }
    return 0;
}

static void *client_main(void *arg)
{
    client_job *j = arg;
    if (send_all(j->fd, j->head, strlen(j->head)) != 0) goto out;
    if (j->raw) {
        for (size_t i = 0; i < j->raw_len; i++) {
            size_t n = j->byte_at_a_time ? 1 : j->raw_len;
            if (send_all(j->fd, j->raw + i, n) != 0) goto out;
            if (!j->byte_at_a_time) break;
            usleep(200);
        }
    } else if (j->body_len) {
        char *chunk = malloc(j->chunk_len);
        size_t off = 0;
        while (chunk && off < j->body_len) {
            size_t n = j->body_len - off < j->chunk_len ? j->body_len - off : j->chunk_len;
            char line[32];
            int ln = snprintf(line, sizeof line, "%zx\r\n", n);
            for (size_t k = 0; k < n; k++) chunk[k] = (char)pattern(off + k);
            if (send_all(j->fd, line, (size_t)ln) || send_all(j->fd, chunk, n) ||
                send_all(j->fd, "\r\n", 2))
                break;
            off += n;
        }
        free(chunk);
        if (off == j->body_len && !j->no_final)
            send_all(j->fd, "0\r\n\r\n", 5);
    }
out:
    if (j->stall_ms > 0) {   /* wait, watching for an early answer (left unread) */
        double t0 = now_s();
        struct pollfd p = { .fd = j->fd, .events = POLLIN };
        if (poll(&p, 1, j->stall_ms) > 0) {
            j->reply_secs = now_s() - t0;
            usleep(100000);   /* let a server that answered stop on its own */
        }
    }
    shutdown(j->fd, SHUT_WR);
    return NULL;
}

/* Run one request: the server side reads it; returns hs_read_request's rc, the
 * server's reply (what the client read, NUL-terminated) and the read time. */
typedef struct {
    int    rc;
    char   reply[1024];
    double secs;
    hs_request req;
} result;

static void run(client_job *j, result *r)
{
    int sv[2];
    memset(r, 0, sizeof *r);
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) { r->rc = -9; return; }
    j->fd = sv[0];
    pthread_t t;
    pthread_create(&t, NULL, client_main, j);
    double t0 = now_s();
    r->rc = hs_read_request(sv[1], &r->req);
    r->secs = now_s() - t0;
    close(sv[1]);   /* a client still writing gets EPIPE, never blocks; the reply stays readable */
    pthread_join(t, NULL);
    size_t got = 0;
    struct pollfd p = { .fd = sv[0], .events = POLLIN };
    while (got + 1 < sizeof r->reply && poll(&p, 1, 500) > 0) {
        ssize_t n = read(sv[0], r->reply + got, sizeof r->reply - 1 - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    r->reply[got] = '\0';
    close(sv[0]);
}

static void done(result *r)
{
    if (r->rc == 0) hs_request_free(&r->req);
}

#define CHUNKED_HEAD "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"

static int body_is(const result *r, const char *want)
{
    return r->rc == 0 && r->req.body_len == strlen(want) &&
           (want[0] == '\0' ? 1 : (r->req.body && memcmp(r->req.body, want, strlen(want)) == 0 &&
                                   r->req.body[r->req.body_len] == '\0'));
}

static void raw_case(const char *head, const char *raw, int one_byte, result *r)
{
    client_job j = { .head = head, .raw = raw, .raw_len = raw ? strlen(raw) : 0,
                     .byte_at_a_time = one_byte };
    run(&j, r);
}

static void test_chunked_framing(void)
{
    result r;
    raw_case(CHUNKED_HEAD, "5\r\nhello\r\n0\r\n\r\n", 0, &r);
    CHECK(body_is(&r, "hello"), "A: one chunk");
    done(&r);
    raw_case(CHUNKED_HEAD, "1\r\na\r\nA\r\n0123456789\r\n1f\r\nabcdefghijklmnopqrstuvwxyz01234\r\n0\r\n\r\n",
             0, &r);
    CHECK(body_is(&r, "a0123456789abcdefghijklmnopqrstuvwxyz01234"), "A: odd sizes, hex case");
    done(&r);
    raw_case(CHUNKED_HEAD, "3;name=v;x\r\nabc\r\n2 ; q=\"1\"\r\nde\r\n0;end\r\nX-Sum: 5\r\nX-T: y\r\n\r\n",
             0, &r);
    CHECK(body_is(&r, "abcde"), "A: extensions and trailers dropped");
    done(&r);
    raw_case(CHUNKED_HEAD, "0\r\n\r\n", 0, &r);
    CHECK(r.rc == 0 && r.req.body_len == 0, "A: empty chunked body");
    done(&r);
    raw_case(CHUNKED_HEAD, "4\r\nwiki\r\n5\r\npedia\r\nE\r\n in\r\n\r\nchunks.\r\n0\r\n\r\n", 1, &r);
    CHECK(body_is(&r, "wikipedia in\r\n\r\nchunks."), "A: one byte at a time");
    done(&r);
}

static int body_matches_pattern(const result *r, size_t n)
{
    if (r->rc != 0 || r->req.body_len != n || !r->req.body) return 0;
    for (size_t i = 0; i < n; i++)
        if ((unsigned char)r->req.body[i] != pattern(i)) return 0;
    return r->req.body[n] == '\0';
}

static void test_large_and_cap(void)
{
    result r;
    client_job j = { .head = CHUNKED_HEAD, .body_len = 65 * MIB + 12345, .chunk_len = 1000003 };
    run(&j, &r);
    CHECK(body_matches_pattern(&r, 65 * MIB + 12345), "B: 65 MiB + odd chunked body, default cap");
    done(&r);

    hs_set_max_body_bytes(MIB);
    client_job at = { .head = CHUNKED_HEAD, .body_len = MIB, .chunk_len = 7777 };
    run(&at, &r);
    CHECK(body_matches_pattern(&r, MIB), "C: body exactly at the cap");
    done(&r);
    client_job over = { .head = CHUNKED_HEAD, .body_len = MIB + 1, .chunk_len = 7777 };
    run(&over, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 413") && strstr(r.reply, "(1 MiB)"),
          "C: one byte over the cap -> 413 with the limit");
    done(&r);
    /* A chunk that declares more than the cap: 413 before any data is sent (the
     * client waits 3 s after the size line; the answer must come well before). */
    client_job big = { .head = CHUNKED_HEAD, .raw = "200000\r\n", .raw_len = 8, .stall_ms = 3000 };
    run(&big, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 413") && big.reply_secs > 0 && big.reply_secs < 1.0,
          "C: a chunk over the cap -> 413 before its data");
    done(&r);
    hs_set_max_body_bytes(0);
}

static void test_malformed(void)
{
    static const char *bad[] = {
        "zz\r\nab\r\n0\r\n\r\n",          /* not hex */
        "\r\n\r\n",                         /* empty size line */
        "2\r\nabcd\r\n0\r\n\r\n",         /* no CRLF after the data */
        "2\nab\r\n0\r\n\r\n",             /* bare LF */
        "2\rXab\r\n0\r\n\r\n",           /* bare CR */
        "2\r\nab\r\n0\r\nno-colon\r\n\r\n", /* trailer without a colon */
        "2 x\r\nab\r\n0\r\n\r\n",         /* junk after the size */
    };
    result r;
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        raw_case(CHUNKED_HEAD, bad[i], 0, &r);
        char msg[64];
        snprintf(msg, sizeof msg, "D: malformed chunking #%zu -> 400", i);
        CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 400"), msg);
        done(&r);
    }
    char longline[8192];
    memset(longline, '0', 5000);
    snprintf(longline + 5000, sizeof longline - 5000, "1\r\na\r\n0\r\n\r\n");
    raw_case(CHUNKED_HEAD, longline, 0, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 400"), "D: overlong size line -> 400");
    done(&r);
    raw_case("POST / HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n", "0\r\n\r\n", 0, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 501"), "D: gzip, chunked -> 501");
    done(&r);
    raw_case("POST / HTTP/1.1\r\nTransfer-Encoding: chunked, gzip\r\n\r\n", "0\r\n\r\n", 0, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 400"), "D: chunked, gzip -> 400");
    done(&r);
    CHECK(hs_transfer_coding("Chunked\r\n") == 1 && hs_transfer_coding(" chunked \r\n") == 1 &&
          hs_transfer_coding("identity\r\n") == -1 && hs_transfer_coding("\r\n") == -1,
          "D: Transfer-Encoding classes");
}

static void test_timeouts(void)
{
    result r;
    hs_set_read_timeout_ms(300);
    client_job mid = { .head = CHUNKED_HEAD, .raw = "a\r\nabc", .raw_len = 6, .stall_ms = 3000 };
    run(&mid, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 408") && r.secs < 1.5,
          "E: chunked client stops mid-chunk -> 408 inside the timeout");
    done(&r);
    client_job nolast = { .head = CHUNKED_HEAD, .body_len = 100, .chunk_len = 10, .no_final = 1,
                          .stall_ms = 3000 };
    run(&nolast, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 408") && r.secs < 1.5,
          "E: chunked client never sends the last chunk -> 408");
    done(&r);
    client_job cl = { .head = "POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n", .raw = "abc",
                      .raw_len = 3, .stall_ms = 3000 };
    run(&cl, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 408") && r.secs < 1.5,
          "E: Content-Length client stops mid-body -> 408");
    done(&r);
    client_job gone = { .head = CHUNKED_HEAD, .raw = "a\r\nabc", .raw_len = 6 };
    run(&gone, &r);
    CHECK(r.rc == -1 && r.reply[0] == '\0' && r.secs < 1.0, "E: client hangs up mid-chunk -> no answer");
    done(&r);
    hs_set_read_timeout_ms(-1);
}

/* F: the client holds the body back until it reads the interim 100. */
static void *continue_client(void *arg)
{
    int fd = *(int *)arg;
    char buf[64] = {0};
    struct pollfd p = { .fd = fd, .events = POLLIN };
    int ok = poll(&p, 1, 2000) > 0 && read(fd, buf, sizeof buf - 1) > 0 &&
             strncmp(buf, "HTTP/1.1 100 Continue\r\n\r\n", 25) == 0;
    if (ok) send_all(fd, "3\r\nxyz\r\n0\r\n\r\n", 13);
    else shutdown(fd, SHUT_RDWR);
    return ok ? arg : NULL;
}

static void test_expect_continue(void)
{
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    const char *head = "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n";
    send_all(sv[0], head, strlen(head));
    pthread_t t;
    pthread_create(&t, NULL, continue_client, &sv[0]);
    hs_request req;
    int rc = hs_read_request(sv[1], &req);
    void *ok = NULL;
    pthread_join(t, &ok);
    CHECK(rc == 0 && ok && req.body_len == 3 && memcmp(req.body, "xyz", 3) == 0,
          "F: chunked + Expect: 100-continue -> 100, then the body");
    if (rc == 0) hs_request_free(&req);
    close(sv[0]);
    close(sv[1]);
}

static void test_content_length(void)
{
    result r;
    raw_case("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\n", "hello", 0, &r);
    CHECK(body_is(&r, "hello"), "G: Content-Length body");
    done(&r);
    raw_case("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", NULL, 0, &r);
    CHECK(r.rc == 0 && r.req.body == NULL && strcmp(r.req.path, "/v1/models") == 0,
          "G: no body");
    done(&r);
    hs_set_max_body_bytes(MIB);
    raw_case("POST / HTTP/1.1\r\nContent-Length: 1048577\r\n\r\n", NULL, 0, &r);
    CHECK(r.rc == -1 && strstr(r.reply, "HTTP/1.1 413"), "G: Content-Length over the cap -> 413");
    done(&r);
    hs_set_max_body_bytes(0);
    raw_case("POST / HTTP/1.1\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n",
             "5\r\nhello\r\n0\r\n\r\n", 0, &r);
    CHECK(body_is(&r, "hello"), "G: Transfer-Encoding wins over Content-Length");
    done(&r);
    raw_case("POST / HTTP/1.1\r\nContent-Length: 30\r\n\r\n", "Transfer-Encoding: chunked\r\n\r\n", 0, &r);
    CHECK(body_is(&r, "Transfer-Encoding: chunked\r\n\r\n"), "G: header-like body bytes stay body");
    done(&r);
}

static void test_settings(void)
{
    size_t b = 0;
    CHECK(hs_parse_max_body_mb("256", &b) == 0 && b == 256 * MIB, "H: --max-body-mb 256");
    CHECK(hs_parse_max_body_mb("0", &b) != 0 && hs_parse_max_body_mb("-1", &b) != 0 &&
          hs_parse_max_body_mb("12x", &b) != 0 && hs_parse_max_body_mb("65537", &b) != 0 &&
          hs_parse_max_body_mb("", &b) != 0, "H: bad --max-body-mb values refused");
    hs_set_max_body_bytes(0);
    CHECK(hs_max_body_bytes() == HS_DEFAULT_MAX_BODY_BYTES && HS_DEFAULT_MAX_BODY_BYTES == 512 * MIB,
          "H: default cap 512 MiB");
    hs_set_max_body_bytes(0);
    setenv("MOLTRA_MAX_BODY_MB", "300", 1);
    CHECK(hs_max_body_bytes() == 300 * MIB, "H: MOLTRA_MAX_BODY_MB");
    hs_set_max_body_bytes(2 * MIB);
    CHECK(hs_max_body_bytes() == 2 * MIB, "H: the flag wins over the env");
    unsetenv("MOLTRA_MAX_BODY_MB");
    hs_set_max_body_bytes(0);
    CHECK(hs_read_timeout_ms() == HS_DEFAULT_READ_TIMEOUT_MS, "H: default read timeout");
}

int main(void)
{
    signal(SIGPIPE, SIG_IGN);
    printf("test_http_chunked\n");
    test_settings();
    test_chunked_framing();
    test_large_and_cap();
    test_malformed();
    test_timeouts();
    test_expect_continue();
    test_content_length();
    if (g_failed) {
        printf("test_http_chunked: %d of %d FAILED\n", g_failed, g_checks);
        return 1;
    }
    printf("test_http_chunked: all %d passed\n", g_checks);
    return 0;
}
