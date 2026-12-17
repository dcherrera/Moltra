/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bpe_pretokenize.c
 * @brief  Pre-token splitter (qwen35/GPT-2, llama-bpe and GPT-4o / o200k modes) feeding ft_encode; the
 *         qwen4 mode adds ignore_merges (a pre-token that is a vocab entry is one id).
 *
 * Rewritten from a behaviour specification
 * (cleanroom_bpe_dequant_spec.md, recorded in docs/cleanroom/README.md) and measured behaviour;
 * the implementer did not see the previous code. The split is a hand-written
 * scanner over a fixed character-class table, tried rule by rule at each position:
 * contraction, letter run, digits, symbol run, whitespace, single code point.
 *
 * @status None
 * @issues - Decoder does not validate continuation bytes (a lead byte swallows whatever
 *           follows, e.g. C3 0A is one code point); stray high bytes classify as Latin-1.
 *         - Contractions are case-insensitive in both modes, ASCII apostrophe only.
 *         - Unknown pre-type warning flag is a non-thread-safe static.
 * @todo   None
 */
#include "bpe_pretokenize.h"
#include "engine.h"
#include "bpe_unicode_classes.h"

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ---------------------------------------------------------------------------
 * Name -> pre-type
 * ------------------------------------------------------------------------- */

int pn_bpe_pre_from_name(const char *pre) {
    if (pre == NULL) return PN_BPE_PRE_QWEN35;
    static const char *const qwen_names[] = { "qwen35", "qwen2", "gpt-2", "default" };
    static const char *const llama_names[] = { "llama-bpe", "llama3", "llama-v3" };
    for (size_t i = 0; i < sizeof qwen_names / sizeof qwen_names[0]; i++)
        if (strcmp(pre, qwen_names[i]) == 0) return PN_BPE_PRE_QWEN35;
    for (size_t i = 0; i < sizeof llama_names / sizeof llama_names[0]; i++)
        if (strcmp(pre, llama_names[i]) == 0) return PN_BPE_PRE_LLAMA3;
    if (strcmp(pre, "qwen4") == 0) return PN_BPE_PRE_QWEN4;
    if (strcmp(pre, "gpt-4o") == 0 || strcmp(pre, "llama4") == 0 || strcmp(pre, "inkling2") == 0)
        return PN_BPE_PRE_GPT4O;
    return PN_BPE_PRE_UNKNOWN;
}

/* ---------------------------------------------------------------------------
 * Lenient UTF-8 decode: width and code point at byte offset p.
 * Continuation bytes are masked, never checked.
 * ------------------------------------------------------------------------- */

static size_t decode_at(const unsigned char *s, size_t len, size_t p, uint32_t *cp) {
    uint32_t c = s[p];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    if ((c & 0xE0) == 0xC0 && p + 1 < len) {
        *cp = ((c & 0x1F) << 6) | (s[p + 1] & 0x3Fu);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && p + 2 < len) {
        *cp = ((c & 0x0F) << 12) | ((s[p + 1] & 0x3Fu) << 6) | (s[p + 2] & 0x3Fu);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && p + 3 < len) {
        *cp = ((c & 0x07) << 18) | ((s[p + 1] & 0x3Fu) << 12) |
              ((s[p + 2] & 0x3Fu) << 6) | (s[p + 3] & 0x3Fu);
        return 4;
    }
    *cp = c;
    return 1;
}

/* ---------------------------------------------------------------------------
 * Character classes: letters, marks and numbers are the Unicode general categories
 * L, M and N (bpe_unicode_classes.h, generated from the UCD), as the reference
 * regexes' \p{L} / \p{M} / \p{N}; whitespace is the White_Space property.
 * ------------------------------------------------------------------------- */

static bool in_ranges(uint32_t cp, const pn_cp_range *r, size_t n) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < r[mid].lo)
            hi = mid;
        else if (cp > r[mid].hi)
            lo = mid + 1;
        else
            return true;
    }
    return false;
}

#define N_RANGES(a) (sizeof(a) / sizeof((a)[0]))

static const pn_cp_range space_ranges[] = {
    { 0x0009, 0x000D },   /* tab, LF, VT, FF, CR */
    { 0x0020, 0x0020 },
    { 0x0085, 0x0085 },
    { 0x00A0, 0x00A0 },
    { 0x1680, 0x1680 },
    { 0x2000, 0x200A },
    { 0x2028, 0x2029 },
    { 0x202F, 0x202F },
    { 0x205F, 0x205F },
    { 0x3000, 0x3000 },
};

static bool cls_letter(uint32_t cp) { return in_ranges(cp, pn_ucd_letter, N_RANGES(pn_ucd_letter)); }
static bool cls_number(uint32_t cp) { return in_ranges(cp, pn_ucd_number, N_RANGES(pn_ucd_number)); }
static bool cls_mark(uint32_t cp)   { return in_ranges(cp, pn_ucd_mark, N_RANGES(pn_ucd_mark)); }
static bool cls_space(uint32_t cp)  { return in_ranges(cp, space_ranges, N_RANGES(space_ranges)); }
static bool cls_newline(uint32_t cp) { return cp == 0x0A || cp == 0x0D; }

/* Mode-dependent derived predicates. `llama` selects the llama-bpe rules. */

static bool is_run(uint32_t cp, bool llama) {
    if (cls_letter(cp)) return true;
    return !llama && cls_mark(cp);
}

static bool is_sym(uint32_t cp, bool llama) {
    if (cls_space(cp) || cls_letter(cp) || cls_number(cp)) return false;
    if (!llama && cls_mark(cp)) return false;
    return true;
}

static bool is_prefix(uint32_t cp) {
    return !cls_newline(cp) && !cls_letter(cp) && !cls_number(cp);
}

/* ---------------------------------------------------------------------------
 * One pre-token: returns the exclusive end offset of the pre-token at pos.
 * ------------------------------------------------------------------------- */

static unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + ('a' - 'A')) : c;
}

static size_t scan_contraction(const unsigned char *s, size_t len, size_t pos) {
    if (s[pos] != '\'' || pos + 1 >= len) return 0;
    unsigned char a = ascii_lower(s[pos + 1]);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return pos + 2;
    if (pos + 2 < len) {
        unsigned char b = ascii_lower(s[pos + 2]);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
            return pos + 3;
    }
    return 0;
}

static size_t scan_letters(const unsigned char *s, size_t len, size_t pos,
                           uint32_t cp0, size_t w0, bool llama) {
    size_t start;
    uint32_t next;
    if (is_prefix(cp0) && pos + w0 < len &&
        (decode_at(s, len, pos + w0, &next), is_run(next, llama))) {
        start = pos + w0;
    } else if (is_run(cp0, llama)) {
        start = pos;
    } else {
        return 0;
    }
    size_t p = start;
    while (p < len) {
        uint32_t cp;
        size_t w = decode_at(s, len, p, &cp);
        if (!is_run(cp, llama)) break;
        p += w;
    }
    return p;
}

static size_t scan_digits(const unsigned char *s, size_t len, size_t pos,
                          uint32_t cp0, size_t w0, bool llama) {
    if (!cls_number(cp0)) return 0;
    size_t p = pos + w0;
    if (!llama) return p;
    for (int extra = 0; extra < 2 && p < len; extra++) {
        uint32_t cp;
        size_t w = decode_at(s, len, p, &cp);
        if (!cls_number(cp)) break;
        p += w;
    }
    return p;
}

static size_t scan_symbols(const unsigned char *s, size_t len, size_t pos,
                           uint32_t cp0, size_t w0, bool llama) {
    size_t start = pos;
    uint32_t cp = cp0;
    if (cp0 == 0x20 && pos + w0 < len) {
        uint32_t next;
        decode_at(s, len, pos + w0, &next);
        if (is_sym(next, llama)) {
            start = pos + w0;
            cp = next;
        }
    }
    if (!is_sym(cp, llama)) return 0;
    size_t p = start;
    while (p < len) {
        uint32_t c;
        size_t w = decode_at(s, len, p, &c);
        if (!is_sym(c, llama)) break;
        p += w;
    }
    while (p < len) {
        uint32_t c;
        size_t w = decode_at(s, len, p, &c);
        if (!cls_newline(c)) break;
        p += w;
    }
    return p;
}

static size_t scan_space(const unsigned char *s, size_t len, size_t pos, uint32_t cp0) {
    if (!cls_space(cp0)) return 0;
    size_t p = pos, last_start = pos, nl_end = 0, n = 0;
    while (p < len) {
        uint32_t c;
        size_t w = decode_at(s, len, p, &c);
        if (!cls_space(c)) break;
        last_start = p;
        p += w;
        n++;
        if (cls_newline(c)) nl_end = p;
    }
    if (nl_end != 0) return nl_end;          /* stop after the last newline */
    if (p < len && n >= 2) return last_start; /* leave one space for the next word */
    return p;
}

/* ---------------------------------------------------------------------------
 * The GPT-4o / o200k split (tokenizer.json's regex, alternatives in order, first match wins):
 *   1  P? U* L+ C?    2  P? U+ L* C?    3  N{1,3}    4  " "? S+ [\r\n/]*    5  \s* [\r\n]+
 *   6  \s+(?!\S)     7  \s+
 * P = one code point not a newline, letter or number; U = Lu Lt Lm Lo M; L = Ll Lm Lo M (the real Unicode
 * case sides, bpe_unicode_classes.h); C = an ASCII-apostrophe contraction (case-insensitive); S = not
 * whitespace, letter or number. Regex backtracking is resolved by hand: in 1, U* gives back to L+ the last
 * code point it can (U and L share Lm Lo M).
 * ------------------------------------------------------------------------- */

static bool cls_upper_side(uint32_t cp) { return in_ranges(cp, pn_ucd_upper_side, N_RANGES(pn_ucd_upper_side)); }
static bool cls_lower_side(uint32_t cp) { return in_ranges(cp, pn_ucd_lower_side, N_RANGES(pn_ucd_lower_side)); }

/* Alternatives 1 and 2 from `start` (after any P): the end, or 0 when neither matches. */
static size_t gpt4o_word(const unsigned char *s, size_t len, size_t start) {
    size_t p = start, upper_end = start, last_lower = 0, end = 0;
    bool any_lower = false;
    uint32_t cp;

    /* 1: U* L+. U* runs to upper_end; L+ starts at the latest position <= upper_end holding an L. */
    while (p < len) {
        size_t w = decode_at(s, len, p, &cp);
        if (!cls_upper_side(cp))
            break;
        if (cls_lower_side(cp))
            last_lower = p, any_lower = true;
        p += w;
    }
    upper_end = p;
    if (p < len && (decode_at(s, len, p, &cp), cls_lower_side(cp)))
        last_lower = p, any_lower = true;
    if (any_lower) {
        p = last_lower;
        while (p < len) {
            size_t w = decode_at(s, len, p, &cp);
            if (!cls_lower_side(cp))
                break;
            p += w;
        }
        end = p;
    } else if (upper_end > start) {
        /* 2: U+ L* (L* is empty here: no L follows the U run). */
        end = upper_end;
    }
    if (end != 0) {
        size_t c = scan_contraction(s, len, end);
        if (c != 0)
            end = c;
    }
    return end;
}

static size_t scan_one_gpt4o(const unsigned char *s, size_t len, size_t pos) {
    uint32_t cp0, cp;
    size_t w0 = decode_at(s, len, pos, &cp0), end, p;

    /* 1, 2: with the optional P first, then without it. */
    if (is_prefix(cp0) && pos + w0 < len && (end = gpt4o_word(s, len, pos + w0)) != 0)
        return end;
    if ((end = gpt4o_word(s, len, pos)) != 0)
        return end;
    /* 3: up to three numbers. */
    if (cls_number(cp0)) {
        p = pos + w0;
        for (int extra = 0; extra < 2 && p < len; extra++) {
            size_t w = decode_at(s, len, p, &cp);
            if (!cls_number(cp))
                break;
            p += w;
        }
        return p;
    }
    /* 4: an optional space, symbols (marks count), then newlines and slashes. */
    p = pos;
    if (cp0 == 0x20 && pos + w0 < len)
        p = pos + w0;
    if (p < len && (decode_at(s, len, p, &cp), !cls_space(cp) && !cls_letter(cp) && !cls_number(cp)) &&
        (p == pos || cp0 == 0x20)) {
        while (p < len) {
            size_t w = decode_at(s, len, p, &cp);
            if (cls_space(cp) || cls_letter(cp) || cls_number(cp))
                break;
            p += w;
        }
        while (p < len) {
            size_t w = decode_at(s, len, p, &cp);
            if (!cls_newline(cp) && cp != '/')
                break;
            p += w;
        }
        return p;
    }
    /* 5-7: whitespace, as the qwen35 split resolves the same three alternatives. */
    if ((end = scan_space(s, len, pos, cp0)) != 0)
        return end;
    return pos + w0;
}

static size_t scan_one(const unsigned char *s, size_t len, size_t pos, bool llama) {
    uint32_t cp0;
    size_t w0 = decode_at(s, len, pos, &cp0);
    size_t end;
    if ((end = scan_contraction(s, len, pos)) != 0) return end;
    if ((end = scan_letters(s, len, pos, cp0, w0, llama)) != 0) return end;
    if ((end = scan_digits(s, len, pos, cp0, w0, llama)) != 0) return end;
    if ((end = scan_symbols(s, len, pos, cp0, w0, llama)) != 0) return end;
    if ((end = scan_space(s, len, pos, cp0)) != 0) return end;
    return pos + w0;
}

/* ---------------------------------------------------------------------------
 * Driver
 * ------------------------------------------------------------------------- */

/* ignore_merges: the id of a vocab entry spelled exactly `enc`, or -1 (never the unk id). */
static int whole_token_id(ft_tokenizer *tok, const char *enc) {
    int id = ft_token_to_id(tok, enc);
    const char *spelled = id >= 0 ? ft_id_to_token(tok, id) : NULL;
    return (spelled && strcmp(spelled, enc) == 0) ? id : -1;
}

static int *encode_with_mode(ft_tokenizer *tok, const char *text, int *length, bool llama,
                             bool ignore_merges, bool gpt4o) {
    *length = 0;
    if (tok == NULL || text == NULL) return calloc(1, sizeof(int));

    const unsigned char *s = (const unsigned char *)text;
    size_t len = strlen(text);

    int *ids = NULL;
    size_t n_ids = 0, cap_ids = 0;
    char *piece = NULL;
    size_t cap_piece = 0;

    size_t pos = 0;
    while (pos < len) {
        size_t end = gpt4o ? scan_one_gpt4o(s, len, pos) : scan_one(s, len, pos, llama);
        if (end <= pos) end = pos + 1;
        size_t plen = end - pos;

        if (plen + 1 > cap_piece) {
            size_t want = cap_piece ? cap_piece : 256;
            while (want < plen + 1) want *= 2;
            char *grown = realloc(piece, want);
            if (grown == NULL) goto fail;
            piece = grown;
            cap_piece = want;
        }
        memcpy(piece, s + pos, plen);
        piece[plen] = '\0';

        char *enc = gpt2_bytes_encode(piece);
        if (enc == NULL) goto fail;
        int sub_n = 0;
        int *sub = NULL;
        const int whole = ignore_merges ? whole_token_id(tok, enc) : -1;
        if (whole >= 0) {
            sub = malloc(sizeof(int));
            if (sub) {
                sub[0] = whole;
                sub_n = 1;
            }
        } else {
            sub = ft_encode(tok, enc, &sub_n);
        }
        free(enc);
        if (sub == NULL) goto fail;

        if (sub_n > 0) {
            size_t need = n_ids + (size_t)sub_n;
            if (need > cap_ids) {
                size_t want = cap_ids ? cap_ids : 256;
                while (want < need) want *= 2;
                int *grown = realloc(ids, want * sizeof(int));
                if (grown == NULL) {
                    free(sub);
                    goto fail;
                }
                ids = grown;
                cap_ids = want;
            }
            memcpy(ids + n_ids, sub, (size_t)sub_n * sizeof(int));
            n_ids = need;
        }
        free(sub);
        pos = end;
    }

    free(piece);
    *length = (int)n_ids;
    if (n_ids == 0) {
        free(ids);
        return calloc(1, sizeof(int));
    }
    return ids;

fail:
    free(piece);
    free(ids);
    return NULL;
}

int *pn_bpe_encode_qwen35(ft_tokenizer *tok, const char *text, int *length) {
    return encode_with_mode(tok, text, length, false, false, false);
}

int *pn_bpe_encode_qwen4(ft_tokenizer *tok, const char *text, int *length) {
    return encode_with_mode(tok, text, length, false, true, false);
}

int *pn_bpe_encode_llama3(ft_tokenizer *tok, const char *text, int *length) {
    return encode_with_mode(tok, text, length, true, false, false);
}

int *pn_bpe_encode_gpt4o(ft_tokenizer *tok, const char *text, int *length) {
    return encode_with_mode(tok, text, length, false, false, true);
}

int pn_bpe_split(int pre, const char *text, size_t *ends, int max) {
    const unsigned char *s = (const unsigned char *)text;
    const size_t len = text ? strlen(text) : 0;
    size_t pos = 0;
    int n = 0;

    while (pos < len) {
        size_t end = pre == PN_BPE_PRE_GPT4O ? scan_one_gpt4o(s, len, pos)
                                             : scan_one(s, len, pos, pre == PN_BPE_PRE_LLAMA3);

        if (end <= pos)
            end = pos + 1;
        if (n < max)
            ends[n] = end;
        n++;
        pos = end;
    }
    return n;
}

int *pn_bpe_encode(ft_tokenizer *tok, const char *text, int *length) {
    int pre = tok ? ft_get_pre_type(tok) : PN_BPE_PRE_QWEN35;
    if (pre == PN_BPE_PRE_LLAMA3) return pn_bpe_encode_llama3(tok, text, length);
    if (pre == PN_BPE_PRE_QWEN4) return pn_bpe_encode_qwen4(tok, text, length);
    if (pre == PN_BPE_PRE_GPT4O) return pn_bpe_encode_gpt4o(tok, text, length);
    if (pre == PN_BPE_PRE_UNKNOWN) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "bpe: tokenizer.ggml.pre is unsupported; falling back to the "
                            "qwen35/GPT-2 pre-tokenizer (token IDs may not match the "
                            "reference for this model)\n");
        }
    }
    return pn_bpe_encode_qwen35(tok, text, length);
}
