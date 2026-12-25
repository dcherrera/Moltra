/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   multipart.h
 * @brief  Bounded multipart/form-data parser (RFC 7578) for request bodies already in memory.
 *
 * The parser copies nothing: each part's name, filename, content type and data point into
 * the caller's body. Limits are fixed so a hostile body cannot make it allocate or loop:
 * at most PN_MP_MAX_PARTS parts, part header blocks of at most PN_MP_MAX_HEADER bytes,
 * a boundary of 1..70 characters (RFC 2046). Data is binary-safe (lengths, not NULs).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_MULTIPART_H
#define PN_SERVE_MULTIPART_H

#include <stddef.h>

#define PN_MP_MAX_PARTS 32
#define PN_MP_MAX_HEADER 4096
#define PN_MP_MAX_BOUNDARY 70

typedef enum {
    PN_MP_OK = 0,
    PN_MP_NO_BOUNDARY,     /* Content-Type is not multipart/form-data with a boundary */
    PN_MP_TRUNCATED,       /* no closing boundary, or a part runs past the body */
    PN_MP_BAD_HEADERS,     /* a part's headers are malformed or too long */
    PN_MP_NO_NAME,         /* a part without Content-Disposition: form-data; name=... */
    PN_MP_TOO_MANY_PARTS,
} pn_mp_error;

/* A field value or attribute: a pointer into the body and a length (not NUL-terminated). */
typedef struct {
    const char *ptr;
    size_t len;
} pn_mp_span;

typedef struct {
    pn_mp_span name;          /* Content-Disposition name="..." */
    pn_mp_span filename;      /* filename="..." (ptr NULL when absent) */
    pn_mp_span content_type;  /* the part's Content-Type (ptr NULL when absent) */
    pn_mp_span data;          /* the part's bytes */
} pn_mp_part;

typedef struct {
    pn_mp_part parts[PN_MP_MAX_PARTS];
    int n_parts;
} pn_mp_form;

/**
 * Read the boundary from a Content-Type header value
 * ("multipart/form-data; boundary=XYZ", the boundary may be quoted).
 * @return 0 and the boundary (NUL-terminated) in out, or PN_MP_NO_BOUNDARY.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_mp_boundary(const char *content_type, char out[PN_MP_MAX_BOUNDARY + 1]);

/**
 * Split body[0..len) into its parts. form keeps pointers into body.
 * @return PN_MP_OK, or the first pn_mp_error met.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_mp_parse(const char *body, size_t len, const char *boundary, pn_mp_form *form);

/** The first part named `name`, or NULL. */
const pn_mp_part *pn_mp_find(const pn_mp_form *form, const char *name);

/** 1 when the span equals the NUL-terminated string s. */
int pn_mp_span_is(pn_mp_span span, const char *s);

/** A plain-words message for an error. */
const char *pn_mp_strerror(int err);

#endif /* PN_SERVE_MULTIPART_H */
