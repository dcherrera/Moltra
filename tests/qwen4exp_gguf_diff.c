/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 converter plan 0.3 check: our GGUF file(s) vs a reference GGUF, local or an https URL
 * read with curl range requests (no full download).
 *   meta     every metadata key except general.* / split.*: same type and bytes (an INT32
 *            array equals a UINT32 one with the same values; noted)
 *   tensors  every tensor: present on both sides, same dims (trailing 1s ignored), same bytes
 *            where both store the same type (others listed)
 *   windows  as tensors, comparing three 1 MB windows (start, middle, end) per tensor
 *   bf16     against a BF16 reference (ggml-org's BF16 GGUF), every tensor through the reference's
 *            values in three windows of 2048 Q8_0 blocks (65536 values otherwise): ours Q8_0 = the
 *            reference re-quantized with gguf-py's Q8_0 rounding, ours F32 = the reference widened,
 *            same type = same bytes. Covers what the Q8_0 reference keeps BF16 (HC, indexer, ...).
 * F32 ssm_a may differ by 1 ulp (we round -exp correctly; torch's float32 exp does not).
 * Usage: qwen4exp_gguf_diff <meta|tensors|windows|bf16> <reference path|URL> <ours.gguf> [ours...]
 * Exit 1 on any difference that is not an allowed one.
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __FAST_MATH__
#error "build with -fno-fast-math: bf16 mode re-quantizes to Q8_0 bit for bit"
#endif

#define WIN ((uint64_t)1 << 20)
#ifndef BLKS
#define BLKS 2048   /* bf16 mode: Q8_0 blocks per window */
#endif

typedef struct { char *name; uint32_t nd; uint64_t dims[4]; uint32_t type; uint64_t off, size; int src; } tens;
typedef struct { char *key; uint32_t type; unsigned char *val; size_t len; } kv_t;
typedef struct { const char *where; FILE *f; unsigned char *hdr; size_t hlen; } src_t;
typedef struct { kv_t *kv; size_t nkv; tens *t; size_t nt; } gguf_t;

static int read_at(src_t *s, uint64_t off, size_t n, unsigned char *out) {
    if (s->f)
        return fseeko(s->f, (off_t)off, SEEK_SET) == 0 && fread(out, 1, n, s->f) == n ? 0 : -1;
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "curl -sfL --retry 5 -r %" PRIu64 "-%" PRIu64 " '%s'", off,
             off + n - 1, s->where);
    FILE *p = popen(cmd, "r");
    size_t got = p ? fread(out, 1, n, p) : 0;
    if (p)
        pclose(p);
    return got == n ? 0 : -1;
}

/* header bytes [0, need): grown in 8 MB steps */
static unsigned char *hdr(src_t *s, size_t need) {
    while (s->hlen < need) {
        size_t step = (size_t)8 << 20;
        s->hdr = realloc(s->hdr, s->hlen + step);
        if (!s->hdr)
            return NULL;
        if (read_at(s, s->hlen, step, s->hdr + s->hlen) != 0) {
            if (!s->f)
                return NULL;
            size_t got;   /* a local file shorter than the step: take what there is */
            fseeko(s->f, (off_t)s->hlen, SEEK_SET);
            got = fread(s->hdr + s->hlen, 1, step, s->f);
            s->hlen += got;
            if (got == 0)
                return NULL;
            continue;
        }
        s->hlen += step;
    }
    return s->hdr;
}

static size_t g_pos;
static src_t *g_s;

static int need(size_t n) { return hdr(g_s, g_pos + n) ? 0 : -1; }

static uint64_t take(size_t n) {
    uint64_t v = 0;
    if (need(n) == 0)
        memcpy(&v, g_s->hdr + g_pos, n);
    g_pos += n;
    return v;
}

static size_t vsize(uint32_t t) {
    static const size_t sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    return t < 13 ? sz[t] : 0;
}

static int skip_value(uint32_t t) {
    if (t == 8) {
        uint64_t n = take(8);
        g_pos += n;
        return need(0);
    }
    if (t == 9) {
        uint32_t et = (uint32_t)take(4);
        uint64_t n = take(8);
        if (vsize(et)) {
            g_pos += vsize(et) * n;
            return need(0);
        }
        for (uint64_t i = 0; i < n; i++)
            if (skip_value(et) != 0)
                return -1;
        return 0;
    }
    if (!vsize(t))
        return -1;
    g_pos += vsize(t);
    return need(0);
}

static char *str(void) {
    uint64_t n = take(8);
    if (need(n) != 0)
        return NULL;
    char *s = malloc(n + 1);
    memcpy(s, g_s->hdr + g_pos, n);
    s[n] = 0;
    g_pos += n;
    return s;
}

static int parse(src_t *s, int src_id, gguf_t *g) {
    uint64_t align = 32;
    g_s = s;
    g_pos = 0;
    if (take(4) != 0x46554747u)
        return -1;
    take(4);
    const uint64_t nt = take(8), nkv = take(8);
    g->kv = realloc(g->kv, (g->nkv + nkv) * sizeof(*g->kv));
    for (uint64_t i = 0; i < nkv; i++) {
        kv_t *k = &g->kv[g->nkv++];
        k->key = str();
        k->type = (uint32_t)take(4);
        const size_t at = g_pos;
        if (!k->key || skip_value(k->type) != 0)
            return -1;
        k->len = g_pos - at;
        k->val = malloc(k->len + 1);
        memcpy(k->val, s->hdr + at, k->len);
        if (!strcmp(k->key, "general.alignment"))
            memcpy(&align, k->val, 4);
    }
    g->t = realloc(g->t, (g->nt + nt) * sizeof(*g->t));
    const size_t first = g->nt;
    for (uint64_t i = 0; i < nt; i++) {
        tens *t = &g->t[g->nt++];
        memset(t, 0, sizeof(*t));
        t->name = str();
        t->nd = (uint32_t)take(4);
        for (uint32_t d = 0; d < t->nd && d < 4; d++)
            t->dims[d] = take(8);
        t->type = (uint32_t)take(4);
        t->off = take(8);
        t->src = src_id;
        uint64_t n = 1;
        for (uint32_t d = 0; d < t->nd; d++)
            n *= t->dims[d];
        t->size = t->type == 0 ? n * 4 : t->type == 1 || t->type == 30 ? n * 2
                : t->type == 8 ? n / 32 * 34 : 0;
        if (!t->name)
            return -1;
    }
    const uint64_t base = (g_pos + align - 1) / align * align;
    for (size_t i = first; i < g->nt; i++)
        g->t[i].off += base;
    return 0;
}

static const kv_t *kv_find(const gguf_t *g, const char *key) {
    for (size_t i = 0; i < g->nkv; i++)
        if (!strcmp(g->kv[i].key, key))
            return &g->kv[i];
    return NULL;
}

/* INT32 array vs UINT32 array with identical bytes after the element type */
static int int_array_alias(const kv_t *a, const kv_t *b) {
    uint32_t ea, eb;
    if (a->type != 9 || b->type != 9 || a->len != b->len || a->len < 12)
        return 0;
    memcpy(&ea, a->val, 4);
    memcpy(&eb, b->val, 4);
    return ((ea == 4 && eb == 5) || (ea == 5 && eb == 4)) && !memcmp(a->val + 4, b->val + 4, a->len - 4);
}

static int skip_key(const char *k) { return !strncmp(k, "general.", 8) || !strncmp(k, "split.", 6); }

static int diff_meta(const gguf_t *ref, const gguf_t *ours) {
    int bad = 0;
    for (int side = 0; side < 2; side++) {
        const gguf_t *a = side ? ours : ref, *b = side ? ref : ours;
        for (size_t i = 0; i < a->nkv; i++) {
            const kv_t *x = &a->kv[i], *y = kv_find(b, x->key);
            if (skip_key(x->key) || (side && y))
                continue;
            if (!y) {
                printf("ONLY     %s (%s)\n", x->key, side ? "ours" : "reference");
                bad++;
            } else if (int_array_alias(x, y)) {
                printf("note     %s: same values, INT32 vs UINT32\n", x->key);
            } else if (x->type != y->type || x->len != y->len || memcmp(x->val, y->val, x->len)) {
                printf("DIFF     %s\n", x->key);
                bad++;
            }
        }
    }
    printf("qwen4exp_gguf_diff meta: %zu vs %zu keys, %d functional differences\n", ours->nkv,
           ref->nkv, bad);
    return bad;
}

static const tens *t_find(const gguf_t *g, const char *name) {
    for (size_t i = 0; i < g->nt; i++)
        if (!strcmp(g->t[i].name, name))
            return &g->t[i];
    return NULL;
}

static int same_dims(const tens *a, const tens *b) {
    uint32_t na = a->nd, nb = b->nd;
    while (na > 1 && a->dims[na - 1] == 1)
        na--;
    while (nb > 1 && b->dims[nb - 1] == 1)
        nb--;
    return na == nb && !memcmp(a->dims, b->dims, na * sizeof(uint64_t));
}

static int ulp1(const unsigned char *a, const unsigned char *b, size_t n) {
    for (size_t i = 0; i + 4 <= n; i += 4) {
        int32_t x, y;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        if (x - y > 1 || y - x > 1)
            return 0;
    }
    return 1;
}

/* 0 equal, 1 differ, 2 ssm_a within 1 ulp, -1 read error */
static int cmp_tensor(src_t *srcs, const tens *r, src_t *rs, const tens *o, int windows) {
    uint64_t at[3] = { 0, 0, 0 }, len[3] = { r->size, 0, 0 };
    int nw = 1, rc = 0;
    if (windows && r->size > 3 * WIN) {
        at[1] = r->size / 2 / 34 * 34;
        at[2] = r->size - WIN;
        len[0] = len[1] = len[2] = WIN;
        nw = 3;
    }
    for (int i = 0; i < nw && rc != -1; i++) {
        unsigned char *a = malloc(len[i] ? len[i] : 1), *b = malloc(len[i] ? len[i] : 1);
        if (!a || !b || read_at(rs, r->off + at[i], len[i], a) || read_at(&srcs[o->src], o->off + at[i], len[i], b))
            rc = -1;
        else if (memcmp(a, b, len[i]))
            rc = r->type == 0 && strstr(r->name, "ssm_a") && ulp1(a, b, len[i]) && rc != 1 ? 2 : 1;
        free(a);
        free(b);
    }
    return rc;
}

static float bf16_f32(const unsigned char *p) {
    const uint32_t u = (uint32_t)(p[0] | p[1] << 8) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* float -> IEEE half, round to nearest even (numpy astype(float16)) */
static uint16_t f32_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const uint32_t mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return sign | 0x7c00u | (mag > 0x7f800000u ? 0x0200u : 0);
    if (mag < 0x00800000u)
        return sign;   /* float subnormals are far below the smallest half */
    const int e = (int)(mag >> 23) - 127 + 15;
    const int shift = e >= 1 ? 13 : 14 - e;
    if (shift > 24)
        return sign;
    const uint32_t m = (mag & 0x7fffffu) | 0x800000u, half = 1u << (shift - 1);
    uint32_t q = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1);
    if (rem > half || (rem == half && (q & 1)))
        q++;
    if (e < 1)
        return sign | (uint16_t)q;   /* subnormal; q == 0x400 is the smallest normal's encoding */
    const uint32_t h = ((uint32_t)e << 10) + (q - 0x400u);
    return sign | (uint16_t)(h >= 0x7c00u ? 0x7c00u : h);
}

/* gguf-py quantize_q8_0 on one block, in float32 as numpy does it */
static void q8_block(const float *x, unsigned char *o) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++)
        if (fabsf(x[i]) > amax)
            amax = fabsf(x[i]);
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h = f32_f16(d);
    o[0] = (unsigned char)h;
    o[1] = (unsigned char)(h >> 8);
    for (int i = 0; i < 32; i++)
        o[2 + i] = (unsigned char)(int8_t)roundf(x[i] * id);
}

/* bf16 mode, one tensor: 0 equal, 1 differ, 2 ssm_a within 1 ulp, 3 not comparable, -1 read error */
static int cmp_via_ref(src_t *srcs, const tens *r, src_t *rs, const tens *o) {
    if (r->type == o->type)
        return cmp_tensor(srcs, r, rs, o, 1);
    if ((r->type != 30 && r->type != 0) || (o->type != 8 && o->type != 0) || !r->size)
        return 3;
    const uint64_t rsz = r->type == 0 ? 4 : 2, unit = o->type == 8 ? 32 : 1, osz = o->type == 8 ? 34 : 4;
    const uint64_t nu = r->size / rsz / unit, w = o->type == 8 ? BLKS : (uint64_t)BLKS * 32;
    uint64_t at[3] = { 0, 0, 0 }, cnt[3] = { nu, 0, 0 };
    int nw = 1, rc = 0;
    if (nu > 3 * w) {
        at[1] = nu / 2;
        at[2] = nu - w;
        cnt[0] = cnt[1] = cnt[2] = w;
        nw = 3;
    }
    for (int i = 0; i < nw && rc != -1; i++) {
        const uint64_t nv = cnt[i] * unit;
        unsigned char *a = malloc(nv * rsz), *b = malloc(cnt[i] * osz), *e = malloc(cnt[i] * osz);
        float *v = malloc(nv * sizeof(float));
        if (!a || !b || !e || !v || read_at(rs, r->off + at[i] * unit * rsz, nv * rsz, a) ||
            read_at(&srcs[o->src], o->off + at[i] * osz, cnt[i] * osz, b))
            rc = -1;
        else {
            for (uint64_t k = 0; k < nv; k++) {
                if (rsz == 2)
                    v[k] = bf16_f32(a + 2 * k);
                else
                    memcpy(&v[k], a + 4 * k, 4);
            }
            for (uint64_t k = 0; k < cnt[i]; k++) {
                if (unit == 32)
                    q8_block(v + 32 * k, e + 34 * k);
                else
                    memcpy(e + 4 * k, &v[k], 4);
            }
#ifdef RED_FLIP   /* red proof build: one expected byte of the named tensor is wrong */
            if (!strcmp(r->name, RED_FLIP) && i == nw - 1)
                e[cnt[i] * osz - 1] ^= 1;
#endif
            if (memcmp(e, b, cnt[i] * osz))
                rc = 1;
        }
        free(a);
        free(b);
        free(e);
        free(v);
    }
    return rc;
}

/* windows: 0 whole tensors, 1 three 1 MB windows, 2 bf16 mode */
static int diff_tensors(gguf_t *ref, src_t *rs, gguf_t *ours, src_t *srcs, int windows) {
    static const char *mode[3] = { "tensors", "windows", "bf16" };
    int same = 0, other = 0, bad = 0;
    for (size_t i = 0; i < ref->nt; i++) {
        const tens *r = &ref->t[i], *o = t_find(ours, r->name);
        if (!o) {
            printf("ONLY     %s (reference)\n", r->name);
            bad++;
        } else if (!same_dims(r, o)) {
            printf("DIMS     %s\n", r->name);
            bad++;
        } else if (windows < 2 && (r->type != o->type || !r->size)) {
            other++;
        } else {
            const int c = windows == 2 ? cmp_via_ref(srcs, r, rs, o) : cmp_tensor(srcs, r, rs, o, windows);
            if (c == 0)
                same++;
            else if (c == 3)
                other++;
            else if (c == 2) {
                printf("ULP1     %s (correctly rounded exp vs torch)\n", r->name);
                other++;
            } else {
                printf("%s %s (type %u)\n", c < 0 ? "READERR " : "BYTES   ", r->name, r->type);
                bad++;
            }
        }
    }
    for (size_t i = 0; i < ours->nt; i++)
        if (!t_find(ref, ours->t[i].name)) {
            printf("ONLY     %s (ours)\n", ours->t[i].name);
            bad++;
        }
    printf("qwen4exp_gguf_diff %s: %d identical, %d other-type, %d bad of %zu\n",
           mode[windows], same, other, bad, ref->nt);
    return bad;
}

static void open_src(src_t *s, const char *where) {
    memset(s, 0, sizeof(*s));
    s->where = where;
    if (strncmp(where, "http", 4) != 0)
        s->f = fopen(where, "rb");
}

int main(int argc, char **argv) {
    if (argc < 4 || (strcmp(argv[1], "meta") && strcmp(argv[1], "tensors") && strcmp(argv[1], "windows") &&
                     strcmp(argv[1], "bf16"))) {
        fprintf(stderr, "usage: %s <meta|tensors|windows|bf16> <reference path|URL> <ours.gguf> [ours...]\n",
                argv[0]);
        return 2;
    }
    src_t rs, srcs[8];
    gguf_t ref = {0}, ours = {0};
    open_src(&rs, argv[2]);
    if ((!rs.f && strncmp(argv[2], "http", 4)) || parse(&rs, 0, &ref) != 0) {
        fprintf(stderr, "qwen4exp_gguf_diff: cannot read %s\n", argv[2]);
        return 2;
    }
    const int n_ours = argc - 3 < 8 ? argc - 3 : 8;
    for (int i = 0; i < n_ours; i++) {
        open_src(&srcs[i], argv[3 + i]);
        if (!srcs[i].f || parse(&srcs[i], i, &ours) != 0) {
            fprintf(stderr, "qwen4exp_gguf_diff: cannot read %s\n", argv[3 + i]);
            return 2;
        }
    }
    const int windows = !strcmp(argv[1], "windows") ? 1 : !strcmp(argv[1], "bf16") ? 2 : 0;
    int bad = !strcmp(argv[1], "meta") ? diff_meta(&ref, &ours) : diff_tensors(&ref, &rs, &ours, srcs, windows);
    return bad ? 1 : 0;
}
