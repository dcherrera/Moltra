/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   multipart.c
 * @brief  Bounded multipart/form-data parser (see multipart.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "multipart.h"

#include <ctype.h>
#include <string.h>
#include <strings.h>

/* First occurrence of needle[0..nlen) in hay[0..hlen), or NULL. */
static const char *find_bytes(const char *hay, size_t hlen, const char *needle, size_t nlen)
{
    if (nlen == 0 || hlen < nlen)
        return NULL;
    const char *end = hay + hlen - nlen;
    for (const char *p = hay; p <= end; p++) {
        p = memchr(p, needle[0], (size_t)(end - p) + 1);
        if (!p)
            return NULL;
        if (memcmp(p, needle, nlen) == 0)
            return p;
    }
    return NULL;
}

int pn_mp_boundary(const char *content_type, char out[PN_MP_MAX_BOUNDARY + 1])
{
    static const char kind[] = "multipart/form-data";
    if (!content_type)
        return PN_MP_NO_BOUNDARY;
    while (*content_type == ' ' || *content_type == '\t')
        content_type++;
    if (strncasecmp(content_type, kind, sizeof kind - 1) != 0)
        return PN_MP_NO_BOUNDARY;
    const char *p = content_type + sizeof kind - 1;
    for (; *p && *p != '\r' && *p != '\n'; p++) {
        if (strncasecmp(p, "boundary=", 9) != 0 || (p[-1] != ';' && p[-1] != ' ' && p[-1] != '\t'))
            continue;
        p += 9;
        int quoted = *p == '"';
        p += quoted;
        size_t n = 0;
        while (p[n] && p[n] != '\r' && p[n] != '\n' &&
               (quoted ? p[n] != '"' : (p[n] != ';' && p[n] != ' ' && p[n] != '\t')))
            n++;
        if (n == 0 || n > PN_MP_MAX_BOUNDARY || (quoted && p[n] != '"'))
            return PN_MP_NO_BOUNDARY;
        memcpy(out, p, n);
        out[n] = '\0';
        return PN_MP_OK;
    }
    return PN_MP_NO_BOUNDARY;
}

/* A Content-Disposition parameter (name="x" or name=x) inside the header value [v, e). */
static pn_mp_span disposition_param(const char *v, const char *e, const char *key)
{
    pn_mp_span s = { NULL, 0 };
    size_t klen = strlen(key);
    for (const char *p = v; p + klen + 1 <= e; p++) {
        if ((p != v && p[-1] != ';' && p[-1] != ' ' && p[-1] != '\t') ||
            strncasecmp(p, key, klen) != 0 || p[klen] != '=')
            continue;
        const char *q = p + klen + 1;
        if (q < e && *q == '"') {
            const char *close = memchr(q + 1, '"', (size_t)(e - q - 1));
            if (!close)
                return s;
            s.ptr = q + 1;
            s.len = (size_t)(close - q - 1);
        } else {
            const char *t = q;
            while (t < e && *t != ';' && *t != ' ' && *t != '\t')
                t++;
            s.ptr = q;
            s.len = (size_t)(t - q);
        }
        return s;
    }
    return s;
}

/* Parse one part's header block [h, e) (lines separated by CRLF) into part. */
static int parse_part_headers(const char *h, const char *e, pn_mp_part *part)
{
    memset(part, 0, sizeof *part);
    int have_disposition = 0;
    while (h < e) {
        const char *line_end = find_bytes(h, (size_t)(e - h), "\r\n", 2);
        if (!line_end)
            line_end = e;
        const char *colon = memchr(h, ':', (size_t)(line_end - h));
        if (!colon)
            return PN_MP_BAD_HEADERS;
        const char *v = colon + 1;
        while (v < line_end && (*v == ' ' || *v == '\t'))
            v++;
        size_t nlen = (size_t)(colon - h);
        if (nlen == 19 && strncasecmp(h, "Content-Disposition", 19) == 0) {
            if ((size_t)(line_end - v) < 9 || strncasecmp(v, "form-data", 9) != 0)
                return PN_MP_BAD_HEADERS;
            part->name = disposition_param(v + 9, line_end, "name");
            part->filename = disposition_param(v + 9, line_end, "filename");
            have_disposition = 1;
        } else if (nlen == 12 && strncasecmp(h, "Content-Type", 12) == 0) {
            part->content_type.ptr = v;
            part->content_type.len = (size_t)(line_end - v);
        }
        h = line_end + 2;
    }
    return have_disposition && part->name.ptr ? PN_MP_OK : PN_MP_NO_NAME;
}

/* After a delimiter at p: "--" closes the body, CRLF (after optional padding) opens a part.
 * Returns 1 for close, 0 for a part (with *next past the CRLF), or -1. */
static int after_delimiter(const char *p, const char *end, const char **next)
{
    if (end - p >= 2 && p[0] == '-' && p[1] == '-')
        return 1;
    while (p < end && (*p == ' ' || *p == '\t'))
        p++;
    if (end - p < 2 || p[0] != '\r' || p[1] != '\n')
        return -1;
    *next = p + 2;
    return 0;
}

int pn_mp_parse(const char *body, size_t len, const char *boundary, pn_mp_form *form)
{
    char delim[PN_MP_MAX_BOUNDARY + 5];   /* "\r\n--" + boundary */
    size_t blen = boundary ? strlen(boundary) : 0;
    form->n_parts = 0;
    if (!body || blen == 0 || blen > PN_MP_MAX_BOUNDARY)
        return PN_MP_NO_BOUNDARY;
    memcpy(delim, "\r\n--", 4);
    memcpy(delim + 4, boundary, blen);
    size_t dlen = blen + 4;
    const char *end = body + len;

    /* The first delimiter may open the body (no leading CRLF) or follow a preamble. */
    const char *p;
    if (len >= dlen - 2 && memcmp(body, delim + 2, dlen - 2) == 0)
        p = body + dlen - 2;
    else if ((p = find_bytes(body, len, delim, dlen)) != NULL)
        p += dlen;
    else
        return PN_MP_TRUNCATED;

    for (;;) {
        const char *part_start;
        int kind = after_delimiter(p, end, &part_start);
        if (kind == 1)
            return form->n_parts > 0 ? PN_MP_OK : PN_MP_TRUNCATED;
        if (kind < 0)
            return PN_MP_TRUNCATED;
        if (form->n_parts == PN_MP_MAX_PARTS)
            return PN_MP_TOO_MANY_PARTS;
        size_t room = (size_t)(end - part_start);
        const char *hdr_end = find_bytes(part_start, room < PN_MP_MAX_HEADER + 4 ? room : PN_MP_MAX_HEADER + 4,
                                         "\r\n\r\n", 4);
        if (!hdr_end)
            return room > PN_MP_MAX_HEADER ? PN_MP_BAD_HEADERS : PN_MP_TRUNCATED;
        pn_mp_part *part = &form->parts[form->n_parts];
        int rc = parse_part_headers(part_start, hdr_end, part);
        if (rc != PN_MP_OK)
            return rc;
        const char *data = hdr_end + 4;
        const char *next = find_bytes(data, (size_t)(end - data), delim, dlen);
        if (!next)
            return PN_MP_TRUNCATED;
        part->data.ptr = data;
        part->data.len = (size_t)(next - data);
        form->n_parts++;
        p = next + dlen;
    }
}

const pn_mp_part *pn_mp_find(const pn_mp_form *form, const char *name)
{
    for (int i = 0; i < form->n_parts; i++)
        if (pn_mp_span_is(form->parts[i].name, name))
            return &form->parts[i];
    return NULL;
}

int pn_mp_span_is(pn_mp_span span, const char *s)
{
    size_t n = strlen(s);
    return span.ptr && span.len == n && memcmp(span.ptr, s, n) == 0;
}

const char *pn_mp_strerror(int err)
{
    switch (err) {
    case PN_MP_OK:             return "ok";
    case PN_MP_NO_BOUNDARY:    return "the body must be multipart/form-data with a boundary";
    case PN_MP_TRUNCATED:      return "the multipart body is truncated (no closing boundary)";
    case PN_MP_BAD_HEADERS:    return "a multipart part has malformed or oversized headers";
    case PN_MP_NO_NAME:        return "a multipart part has no form-data name";
    case PN_MP_TOO_MANY_PARTS: return "the multipart body has too many parts";
    default:                   return "malformed multipart body";
    }
}
