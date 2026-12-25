/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file http_body.h
 * @brief Request-body reading for http_server.c: reads with a timeout, the
 *        chunked decoder (RFC 9112 7.1) with the body cap enforced as bytes
 *        arrive, the Transfer-Encoding check and the drain after a refusal.
 *        The cap and timeout settings are public in http_server.h.
 *
 * @status Complete
 * @issues None
 * @todo None
 */

#ifndef PN_SERVE_HTTP_BODY_H
#define PN_SERVE_HTTP_BODY_H

#include <stddef.h>
#include <sys/types.h>

/* Request-read results below zero. */
#define HS_RD_EOF     (-1)   /* client closed or the socket failed: nothing to answer */
#define HS_RD_TIMEOUT (-2)   /* no byte within the read timeout: 408 */
#define HS_RD_BAD     (-3)   /* malformed chunked framing: 400 */
#define HS_RD_BIG     (-4)   /* the body would pass the cap: 413 */
#define HS_RD_OOM     (-5)   /* the body buffer could not grow: 500 */

/* Body bytes: buf[pos..len) came in with the headers; once used up, buf[0..cap)
 * is refilled from fd. */
typedef struct {
    int    fd;
    char  *buf;
    size_t pos, len, cap;
    int    timeout_ms;   /* per read, 0 = wait forever */
} hs_in;

/**
 * One read that waits at most timeout_ms (0 = forever) for the first byte.
 * @return >0 bytes, 0 at EOF, HS_RD_EOF on error, HS_RD_TIMEOUT
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
ssize_t hs_read_timed(int fd, void *dst, size_t n, int timeout_ms);

/**
 * Decode a chunked body into *out (owned, NUL-terminated; NULL when empty) and
 * *out_len. The buffer grows only with bytes that arrived and never past max + 1;
 * a chunk that would take the body past max is refused before its data is read.
 * Chunk extensions and trailer fields are read and dropped.
 * @return 0, or HS_RD_BAD / HS_RD_BIG / HS_RD_TIMEOUT / HS_RD_EOF / HS_RD_OOM
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int hs_read_chunked(hs_in *in, size_t max, char **out, size_t *out_len);

/**
 * Classify a Transfer-Encoding value (ends at CRLF or NUL).
 * @return 1 exactly chunked; -1 chunked is not the last coding (400, RFC 9112 6.3);
 *         -2 another coding before chunked (501)
 */
int hs_transfer_coding(const char *te);

/**
 * After refusing an upload that may still be arriving: send FIN, then read and
 * drop what the client still sends for up to 2 s, so it reads the answer instead
 * of a connection reset.
 */
void hs_drain_input(int fd);

#endif /* PN_SERVE_HTTP_BODY_H */
