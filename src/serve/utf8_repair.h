/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file utf8_repair.h
 * @brief UTF-8 well-formedness for text the serve puts in JSON: classify one
 *        sequence, replace ill-formed bytes with U+FFFD, and carry a character
 *        split across two stream chunks until its last byte arrives.
 *
 * @status Complete.
 * @issues None
 * @todo None
 *
 * Why it exists.  A sampled token can be a byte-fallback piece (<0x94>) that is
 * only part of a character, or one that never becomes one.  Raw, such bytes make
 * the response invalid JSON (RFC 8259 §8.1 requires UTF-8) and strict clients
 * reject the whole response.
 *
 * Replacement follows the Unicode "maximal subpart" practice (Unicode §3.9,
 * U+FFFD substitution; what WHATWG decoders and Python's errors="replace" do):
 * each maximal prefix of a well-formed sequence that cannot be completed becomes
 * one U+FFFD, and every other ill-formed byte becomes its own U+FFFD.  Overlongs
 * (C0 AF, E0 80 80), surrogates (ED A0 80) and code points above U+10FFFF
 * (F4 90 ..) are ill-formed by Table 3-7.  Replacement is local, so repairing
 * a text in chunks with a u8_carry gives exactly the bytes of repairing it whole.
 *
 * Header-only, libc-only: the emitter, the JSON writer and the canonical tool
 * argument stream all link it without a new object file.
 */

#ifndef PN_SERVE_UTF8_REPAIR_H
#define PN_SERVE_UTF8_REPAIR_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define U8_REPLACEMENT     "\xEF\xBF\xBD"   /* U+FFFD */
#define U8_REPLACEMENT_LEN 3

typedef enum {
    U8_SEQ_VALID = 0,    /* one whole well-formed character */
    U8_SEQ_INVALID,      /* ill-formed: replace these bytes with one U+FFFD */
    U8_SEQ_INCOMPLETE,   /* a well-formed prefix cut short by the buffer end */
} u8_seq_kind;

/* Bytes of a character split across chunks, waiting for the rest (<= 3). */
typedef struct {
    char   bytes[4];
    size_t len;
} u8_carry;

/**
 * Classify the sequence starting at s[0] (n >= 1).  *len is the bytes it
 * covers: the whole character (VALID), the maximal subpart (INVALID, >= 1), or
 * all n bytes (INCOMPLETE).
 */
static inline u8_seq_kind u8_classify(const char *s, size_t n, size_t *len)
{
    const unsigned char *u = (const unsigned char *)s;
    unsigned char lead = u[0], lo = 0x80, hi = 0xBF;
    size_t need;
    if (lead < 0x80) { *len = 1; return U8_SEQ_VALID; }
    if (lead >= 0xC2 && lead <= 0xDF)      need = 2;
    else if (lead >= 0xE0 && lead <= 0xEF) need = 3;
    else if (lead >= 0xF0 && lead <= 0xF4) need = 4;
    else { *len = 1; return U8_SEQ_INVALID; }   /* 80-C1, F5-FF */
    if (lead == 0xE0) lo = 0xA0;                /* no overlong 3-byte */
    if (lead == 0xED) hi = 0x9F;                /* no surrogates */
    if (lead == 0xF0) lo = 0x90;                /* no overlong 4-byte */
    if (lead == 0xF4) hi = 0x8F;                /* nothing above U+10FFFF */
    for (size_t i = 1; i < need; i++) {
        if (i >= n) { *len = n; return U8_SEQ_INCOMPLETE; }
        unsigned char b = u[i];
        if (b < (i == 1 ? lo : 0x80) || b > (i == 1 ? hi : 0xBF)) {
            *len = i;
            return U8_SEQ_INVALID;
        }
    }
    *len = need;
    return U8_SEQ_VALID;
}

/**
 * Length of the trailing bytes of s[0,n) that are a well-formed but unfinished
 * character (0 to 3) — what a stream must hold back until the next chunk.
 */
static inline size_t u8_incomplete_tail(const char *s, size_t n)
{
    for (size_t k = 1; k <= 3 && k <= n; k++) {
        size_t len;
        if (u8_classify(s + n - k, k, &len) == U8_SEQ_INCOMPLETE) return k;
    }
    return 0;
}

/**
 * Copy s[0,n) to out with every ill-formed or incomplete sequence replaced by
 * U+FFFD.  `out` holds at least 3 * n bytes (each byte can become U+FFFD).
 * Returns the bytes written; well-formed input comes through byte-identical.
 */
static inline size_t u8_repair(const char *s, size_t n, char *out)
{
    size_t i = 0, o = 0;
    while (i < n) {
        size_t len;
        if (u8_classify(s + i, n - i, &len) == U8_SEQ_VALID) {
            memcpy(out + o, s + i, len);
            o += len;
        } else {
            memcpy(out + o, U8_REPLACEMENT, U8_REPLACEMENT_LEN);
            o += U8_REPLACEMENT_LEN;
        }
        i += len;
    }
    return o;
}

/* Bytes u8_carry_repair may write for an n-byte chunk. */
static inline size_t u8_carry_repair_cap(const u8_carry *carry, size_t n)
{
    return 3 * (carry->len + n);
}

/**
 * Repair the stream chunk `carry` + s[0,n) into `out` (u8_carry_repair_cap
 * bytes).  An unfinished character at the end stays in `carry` for the next
 * chunk unless `final`, when it becomes U+FFFD.  Returns the bytes written.
 */
static inline size_t u8_carry_repair(u8_carry *carry, const char *s, size_t n,
                                     char *out, bool final)
{
    size_t o = 0;
    if (carry->len > 0) {
        /* The carry is always a well-formed prefix, so the character it starts
         * ends inside the first 3 bytes of s (or is ill-formed there). */
        char head[7];
        size_t take = n < 3 ? n : 3, len;
        memcpy(head, carry->bytes, carry->len);
        memcpy(head + carry->len, s, take);
        u8_seq_kind kind = u8_classify(head, carry->len + take, &len);
        if (kind == U8_SEQ_INCOMPLETE && !final) {
            memcpy(carry->bytes + carry->len, s, n);   /* n < 3 here */
            carry->len += n;
            return 0;
        }
        if (kind == U8_SEQ_VALID) {
            memcpy(out, head, len);
            o = len;
        } else {
            memcpy(out, U8_REPLACEMENT, U8_REPLACEMENT_LEN);
            o = U8_REPLACEMENT_LEN;
        }
        s += len - carry->len;   /* a maximal subpart covers the whole carry */
        n -= len - carry->len;
        carry->len = 0;
    }
    size_t held = final ? 0 : u8_incomplete_tail(s, n);
    o += u8_repair(s, n - held, out + o);
    memcpy(carry->bytes, s + n - held, held);
    carry->len = held;
    return o;
}

#endif /* PN_SERVE_UTF8_REPAIR_H */
