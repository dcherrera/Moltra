/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file http_body.c
 * @brief Request-body reading (see http_body.h) and the body cap / read timeout
 *        settings (http_server.h).
 *
 * @status Complete
 * @issues None
 * @todo None
 */

#include "http_body.h"
#include "http_server.h"
#include "../core/pn_env.h"

#include <errno.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* Longest chunk-size line (size + extensions) and the whole trailer section. */
#define HS_CHUNK_LINE_MAX 4096
#define HS_TRAILERS_MAX   16384
/* A chunked body grows by at most this much per read, so memory follows the
 * bytes that arrived, never a declared chunk size. */
#define HS_CHUNK_READ_STEP ((size_t)1 << 20)
/* After an early 413/400/408 the rest of the upload is read and dropped for at most
 * this long, so the client sees the answer instead of a reset. */
#define HS_DRAIN_MS 2000

/* 0 = not set: MOLTRA_MAX_BODY_MB, else the default (resolved on first use). */
static _Atomic size_t g_max_body_bytes;
/* -1 = not set: MOLTRA_READ_TIMEOUT_MS, else the default. */
static _Atomic int g_read_timeout_ms = -1;

int hs_parse_max_body_mb(const char *s, size_t *bytes)
{
    char *end = NULL;
    if (!s || *s < '0' || *s > '9')
        return -1;
    errno = 0;
    unsigned long long mb = strtoull(s, &end, 10);
    if (errno || *end || mb == 0 || mb > HS_MAX_BODY_MB_LIMIT)
        return -1;
    *bytes = (size_t)mb << 20;
    return 0;
}

void hs_set_max_body_bytes(size_t bytes)
{
    atomic_store(&g_max_body_bytes, bytes);
}

size_t hs_max_body_bytes(void)
{
    size_t v = atomic_load(&g_max_body_bytes);
    if (v)
        return v;
    v = HS_DEFAULT_MAX_BODY_BYTES;
    const char *e = pn_env("MAX_BODY_MB");
    if (e && hs_parse_max_body_mb(e, &v) != 0) {
        fprintf(stderr, "serve: ignoring MOLTRA_MAX_BODY_MB='%s' (want 1..%d MiB)\n", e,
                HS_MAX_BODY_MB_LIMIT);
        v = HS_DEFAULT_MAX_BODY_BYTES;
    }
    atomic_store(&g_max_body_bytes, v);
    return v;
}

void hs_set_read_timeout_ms(int ms)
{
    atomic_store(&g_read_timeout_ms, ms < 0 ? -1 : ms);
}

int hs_read_timeout_ms(void)
{
    int v = atomic_load(&g_read_timeout_ms);
    if (v >= 0)
        return v;
    v = HS_DEFAULT_READ_TIMEOUT_MS;
    const char *e = pn_env("READ_TIMEOUT_MS");
    if (e) {
        char *end = NULL;
        long ms = strtol(e, &end, 10);
        if (*e && !*end && ms >= 0 && ms <= 86400000L)
            v = (int)ms;
        else
            fprintf(stderr, "serve: ignoring MOLTRA_READ_TIMEOUT_MS='%s'\n", e);
    }
    atomic_store(&g_read_timeout_ms, v);
    return v;
}

/* One read that waits at most timeout_ms (0 = forever) for the first byte:
 * >0 bytes, 0 at EOF, HS_RD_EOF on error, HS_RD_TIMEOUT. */
ssize_t hs_read_timed(int fd, void *dst, size_t n, int timeout_ms)
{
    for (;;) {
        if (timeout_ms > 0) {
            struct pollfd p = { .fd = fd, .events = POLLIN };
            int r = poll(&p, 1, timeout_ms);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) return HS_RD_EOF;
            if (r == 0) return HS_RD_TIMEOUT;
        }
        ssize_t got = read(fd, dst, n);
        if (got < 0 && errno == EINTR) continue;
        return got < 0 ? HS_RD_EOF : got;
    }
}

/* The next byte (0..255), or HS_RD_EOF / HS_RD_TIMEOUT. */
static int in_byte(hs_in *in)
{
    if (in->pos == in->len) {
        ssize_t n = hs_read_timed(in->fd, in->buf, in->cap, in->timeout_ms);
        if (n == HS_RD_TIMEOUT) return HS_RD_TIMEOUT;
        if (n <= 0) return HS_RD_EOF;
        in->pos = 0;
        in->len = (size_t)n;
    }
    return (unsigned char)in->buf[in->pos++];
}

/* Up to n bytes into dst, never more than asked (the socket is read straight into
 * dst once the buffer is empty). >0 bytes, or HS_RD_EOF / HS_RD_TIMEOUT. */
static ssize_t in_data(hs_in *in, char *dst, size_t n)
{
    if (in->pos < in->len) {
        size_t k = in->len - in->pos < n ? in->len - in->pos : n;
        memcpy(dst, in->buf + in->pos, k);
        in->pos += k;
        return (ssize_t)k;
    }
    ssize_t got = hs_read_timed(in->fd, dst, n, in->timeout_ms);
    if (got == HS_RD_TIMEOUT) return HS_RD_TIMEOUT;
    return got > 0 ? got : HS_RD_EOF;
}

/* One CRLF-ended line into line[0..max) without the CRLF. Its length, or
 * HS_RD_BAD (too long, a bare CR or LF), HS_RD_EOF, HS_RD_TIMEOUT. */
static long in_line(hs_in *in, char *line, size_t max)
{
    size_t n = 0;
    for (;;) {
        int c = in_byte(in);
        if (c < 0) return c;
        if (c == '\r') {
            c = in_byte(in);
            if (c < 0) return c;
            if (c != '\n') return HS_RD_BAD;
            line[n] = '\0';
            return (long)n;
        }
        if (c == '\n' || n + 1 >= max) return HS_RD_BAD;
        line[n++] = (char)c;
    }
}

/* A chunk-size line: 1*HEXDIG [BWS] [";" extensions (ignored)]. 0 with *size
 * (saturated at SIZE_MAX, which any cap refuses), or -1 when malformed. */
static int parse_chunk_size(const char *line, size_t *size)
{
    size_t v = 0;
    const char *p = line;
    for (;; p++) {
        int d;
        if (*p >= '0' && *p <= '9') d = *p - '0';
        else if (*p >= 'a' && *p <= 'f') d = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'F') d = *p - 'A' + 10;
        else break;
        v = v > (SIZE_MAX - (size_t)d) / 16 ? SIZE_MAX : v * 16 + (size_t)d;
    }
    if (p == line) return -1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p && *p != ';') return -1;
    *size = v;
    return 0;
}

/* Decode a chunked body (RFC 9112 7.1) into *out (NUL-terminated, NULL when empty).
 * The buffer grows only with bytes that arrived and never past max + 1; a chunk
 * that would cross max is refused before its data is read. Trailers are read and
 * dropped. 0, or an HS_RD_* code. */
int hs_read_chunked(hs_in *in, size_t max, char **out, size_t *out_len)
{
    char line[HS_CHUNK_LINE_MAX];
    char *body = NULL;
    size_t total = 0, bcap = 0, trailer_bytes = 0;
    int rc = 0;

    for (;;) {
        long n = in_line(in, line, sizeof line);
        size_t size = 0;
        if (n < 0) { rc = (int)n; goto fail; }
        if (parse_chunk_size(line, &size) != 0) { rc = HS_RD_BAD; goto fail; }
        if (size == 0) break;
        if (size > max - total) { rc = HS_RD_BIG; goto fail; }
        while (size > 0) {
            size_t want = size < HS_CHUNK_READ_STEP ? size : HS_CHUNK_READ_STEP;
            if (total + want + 1 > bcap) {
                size_t ncap = bcap ? bcap * 2 : (size_t)65536;
                while (ncap < total + want + 1) ncap *= 2;
                if (ncap > max + 1) ncap = max + 1;
                char *g = realloc(body, ncap);
                if (!g) { rc = HS_RD_OOM; goto fail; }
                body = g;
                bcap = ncap;
            }
            ssize_t got = in_data(in, body + total, want);
            if (got < 0) { rc = (int)got; goto fail; }
            total += (size_t)got;
            size -= (size_t)got;
        }
        int c1 = in_byte(in);   /* the CRLF that ends the chunk data */
        int c2 = c1 == '\r' ? in_byte(in) : c1;
        if (c1 != '\r' || c2 != '\n') {
            int e = c1 < 0 ? c1 : c2;
            rc = (e == HS_RD_EOF || e == HS_RD_TIMEOUT) ? e : HS_RD_BAD;
            goto fail;
        }
    }
    for (;;) {   /* trailer fields, then the blank line that ends the message */
        long n = in_line(in, line, sizeof line);
        if (n < 0) { rc = (int)n; goto fail; }
        if (n == 0) break;
        trailer_bytes += (size_t)n + 2;
        if (trailer_bytes > HS_TRAILERS_MAX || !strchr(line, ':')) { rc = HS_RD_BAD; goto fail; }
    }
    if (body) body[total] = '\0';
    *out = body;
    *out_len = total;
    return 0;
fail:
    free(body);
    return rc;
}

/* Transfer-Encoding value: 1 = exactly chunked, 0 never, -1 = chunked is not the
 * last coding (400, RFC 9112 6.3), -2 = another coding before chunked (501). */
int hs_transfer_coding(const char *te)
{
    const char *end = te + strcspn(te, "\r\n");
    const char *last = te;
    int codings = 0;
    for (const char *p = te; p < end; p++)
        if (*p == ',') { last = p + 1; codings++; }
    codings++;
    while (last < end && (*last == ' ' || *last == '\t')) last++;
    const char *e = end;
    while (e > last && (e[-1] == ' ' || e[-1] == '\t')) e--;
    if ((size_t)(e - last) != 7 || strncasecmp(last, "chunked", 7) != 0)
        return -1;
    return codings == 1 ? 1 : -2;
}

/* After refusing an upload that may still be arriving: send FIN, then read and
 * drop what the client still sends for up to HS_DRAIN_MS, so it reads the answer
 * instead of a connection reset. */
void hs_drain_input(int fd)
{
    char sink[16384];
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    shutdown(fd, SHUT_WR);
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t);
        long left = HS_DRAIN_MS - ((t.tv_sec - t0.tv_sec) * 1000L +
                                   (t.tv_nsec - t0.tv_nsec) / 1000000L);
        if (left <= 0 || hs_read_timed(fd, sink, sizeof sink, (int)left) <= 0)
            return;
    }
}

