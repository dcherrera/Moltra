/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * moltra-convert rife on synthetic checkpoints written as torch.save does (stored zip + protocol-2
 * pickle, `module.` names): the GGUF holds every tensor in rife_arch.h order with reversed dims, the
 * bytes as stored and the rife.* metadata, twice byte-identical; wrong shapes, a missing tensor, f16
 * storage and pickle content that is not a state_dict are refused; training-only modules (teacher, caltime)
 * are left out and any other extra tensor is refused. pn_rife_bind on the result points at every tensor and
 * refuses a table with a wrong name, type, shape or count.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "src/convert/rife_convert.h"
#include "src/formats/gguf.h"
#include "src/models/rife_arch.h"
#include "src/models/rife_load.h"

#define DIR "build/scratch"
#define PKL DIR "/rife_test_flownet.pkl"
#define OUT DIR "/rife_test.gguf"
#define OUT2 DIR "/rife_test2.gguf"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

typedef struct { uint8_t *p; size_t n, cap; } buf;

static void put(buf *b, const void *src, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void put1(buf *b, uint8_t v) { put(b, &v, 1); }
static void put_le(buf *b, uint64_t v, int bytes)
{
    for (int i = 0; i < bytes; i++)
        put1(b, (uint8_t)(v >> (8 * i)));
}
static void pk_str(buf *b, const char *s)
{
    put1(b, 'X');
    put_le(b, strlen(s), 4);
    put(b, s, strlen(s));
}
static void pk_int(buf *b, int64_t v)
{
    if (v < 256) { put1(b, 'K'); put1(b, (uint8_t)v); }
    else if (v < 65536) { put1(b, 'M'); put_le(b, (uint64_t)v, 2); }
    else { put1(b, 'J'); put_le(b, (uint64_t)v, 4); }
}
static void pk_global(buf *b, const char *mod, const char *cls)
{
    put1(b, 'c'); put(b, mod, strlen(mod)); put1(b, '\n'); put(b, cls, strlen(cls)); put1(b, '\n');
}

typedef struct {
    int drop_last;    /* 157 tensors */
    int bad_shape;    /* block2.lastconv.0.weight with in/out swapped */
    int half;         /* encode.cnn0.bias as HalfStorage */
    int extra_global; /* a torch class as a metadata value */
    int training;     /* + teacher.* and caltime.* tensors, as the official checkpoint has */
    int unknown;      /* + a tensor RIFE does not have */
} opts;

static float value_of(int t, int64_t e) { return (float)(t * 4096 + (e % 4093)) * 0.25f; }

/* Spec i's shape as written to the checkpoint. */
static void shape_of(const pn_rife_tensor_spec *s, const opts *o, int64_t out[4])
{
    memcpy(out, s->shape, sizeof(s->shape));
    if (o->bad_shape && strcmp(s->name, "block2.lastconv.0.weight") == 0) {
        out[0] = s->shape[1];
        out[1] = s->shape[0];
    }
}

static int write_checkpoint(const opts *o)
{
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS + 3];
    int n = pn_rife_expected(spec) - (o->drop_last ? 1 : 0);
    const char *extra[3];
    int nx = 0;
    if (o->training) { extra[nx++] = "teacher.conv0.0.0.weight"; extra[nx++] = "caltime.8.bias"; }
    if (o->unknown) extra[nx++] = "refine.conv.weight";
    for (int x = 0; x < nx; x++, n++) {
        snprintf(spec[n].name, sizeof(spec[n].name), "%s", extra[x]);
        spec[n].ndim = 1;
        spec[n].shape[0] = 4;
    }
    buf pk = { 0 }, z = { 0 }, cd = { 0 };
    buf *store = calloc((size_t)n, sizeof(buf));
    int memo = 0;
    put1(&pk, 0x80); put1(&pk, 2);
    pk_global(&pk, "collections", "OrderedDict");
    put1(&pk, ')'); put1(&pk, 'R');
    put1(&pk, 'q'); put1(&pk, (uint8_t)memo++);
    put1(&pk, '(');
    for (int i = 0; i < n; i++) {
        /* write in reverse so the converter's reorder is exercised */
        int t = n - 1 - i;
        int64_t shape[4];
        shape_of(&spec[t], o, shape);
        int64_t numel = pn_rife_numel(&spec[t]);
        int half = o->half && strcmp(spec[t].name, "encode.cnn0.bias") == 0;
        for (int64_t e = 0; e < numel; e++) {
            float v = value_of(t, e);
            if (half) put(&store[i], &v, 2); else put(&store[i], &v, 4);
        }
        char name[64], key[16];
        snprintf(name, sizeof(name), "module.%s", spec[t].name);
        snprintf(key, sizeof(key), "%d", i);
        pk_str(&pk, name);
        pk_global(&pk, "torch._utils", "_rebuild_tensor_v2");
        put1(&pk, '(');
        put1(&pk, '(');
        pk_str(&pk, "storage");
        pk_global(&pk, "torch", half ? "HalfStorage" : "FloatStorage");
        pk_str(&pk, key);
        pk_str(&pk, "cpu");
        pk_int(&pk, numel);
        put1(&pk, 't'); put1(&pk, 'Q');
        pk_int(&pk, 0);
        put1(&pk, '(');
        for (int d = 0; d < spec[t].ndim; d++) pk_int(&pk, shape[d]);
        put1(&pk, 't');
        put1(&pk, '(');
        int64_t st = 1, strides[4];
        for (int d = spec[t].ndim - 1; d >= 0; d--) { strides[d] = st; st *= shape[d]; }
        for (int d = 0; d < spec[t].ndim; d++) pk_int(&pk, strides[d]);
        put1(&pk, 't');
        put1(&pk, 0x89);
        pk_global(&pk, "collections", "OrderedDict");
        put1(&pk, ')'); put1(&pk, 'R');
        put1(&pk, 't'); put1(&pk, 'R');
    }
    put1(&pk, 'u');
    put1(&pk, '}');
    if (o->extra_global) { pk_str(&pk, "x"); pk_global(&pk, "torch.nn", "Conv2d"); put1(&pk, 's'); }
    put1(&pk, 'b');
    put1(&pk, '.');

    int members = n + 1;
    for (int m = 0; m < members; m++) {
        char name[64];
        buf *d = m == 0 ? &pk : &store[m - 1];
        if (m == 0) snprintf(name, sizeof(name), "flownet/data.pkl");
        else snprintf(name, sizeof(name), "flownet/data/%d", m - 1);
        uint32_t off = (uint32_t)z.n;
        uint16_t nl = (uint16_t)strlen(name);
        put_le(&z, 0x04034b50, 4); put_le(&z, 20, 2); put_le(&z, 0, 4); put_le(&z, 0, 4); put_le(&z, 0, 4);
        put_le(&z, d->n, 4); put_le(&z, d->n, 4); put_le(&z, nl, 2); put_le(&z, 0, 2); put(&z, name, nl);
        put(&z, d->p, d->n);
        put_le(&cd, 0x02014b50, 4); put_le(&cd, 20, 2); put_le(&cd, 20, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2);
        put_le(&cd, 0, 4); put_le(&cd, 0, 4); put_le(&cd, d->n, 4); put_le(&cd, d->n, 4); put_le(&cd, nl, 2);
        put_le(&cd, 0, 4); put_le(&cd, 0, 4); put_le(&cd, 0, 4); put_le(&cd, off, 4); put(&cd, name, nl);
    }
    uint32_t cd_off = (uint32_t)z.n;
    put(&z, cd.p, cd.n);
    put_le(&z, 0x06054b50, 4); put_le(&z, 0, 4); put_le(&z, (uint64_t)members, 2); put_le(&z, (uint64_t)members, 2);
    put_le(&z, cd.n, 4); put_le(&z, cd_off, 4); put_le(&z, 0, 2);
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    FILE *f = fopen(PKL, "wb");
    int ok = f && fwrite(z.p, 1, z.n, f) == z.n;
    if (f) fclose(f);
    for (int i = 0; i < n; i++) free(store[i].p);
    free(store); free(pk.p); free(z.p); free(cd.p);
    return ok;
}

static int file_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int eq = fa && fb;
    while (eq) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) eq = 0;
        if (ca == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return eq;
}

/* pn_rife_bind on the converted file, then on copies of its tensor table with one thing wrong */
static void bind_refused(pn_gguf_file *g, const char *want)
{
    pn_rife_weights w;
    char err[256] = "";
    CHECK(pn_rife_bind(g, &w, err, sizeof(err)) == -1);
    if (!strstr(err, want)) printf("  bind err \"%s\" lacks \"%s\"\n", err, want);
    CHECK(strstr(err, want) != NULL);
}

static void test_bind(pn_gguf_file *g)
{
    pn_rife_weights w;
    char err[256] = "";
    int rc = pn_rife_bind(g, &w, err, sizeof(err));
    if (rc) printf("  bind: %s\n", err);
    CHECK(rc == 0 && w.pad_to == 64);
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    int ok = rc == 0;
    for (int t = 0; ok && t < PN_RIFE_TENSORS; t++)
        ok = w.t[t] == pn_gguf_tensor_data(g, spec[t].name) && w.t[t][0] == value_of(t, 0) &&
             w.t[t][pn_rife_numel(&spec[t]) - 1] == value_of(t, pn_rife_numel(&spec[t]) - 1);
    CHECK(ok);
    pn_gguf_tensor_info *ti = &g->tensors[57], keep = *ti;
    ti->dims[0]++;
    bind_refused(g, "block1.convblock.5.conv.weight has the wrong shape");
    *ti = keep;
    ti->type = GGUF_QUANT_F16;
    bind_refused(g, "is not f32");
    *ti = keep;
    ti->name = g->tensors[42].name;  /* same length, other block */
    bind_refused(g, "tensor 57 is block1.convblock.0.conv.weight");
    *ti = keep;
    ti->offset = g->data_size;
    bind_refused(g, "outside the data section");
    *ti = keep;
    g->n_tensors--;
    bind_refused(g, "157 tensors");
    g->n_tensors++;
    CHECK(pn_rife_bind(g, &w, err, sizeof(err)) == 0);
}

static void test_good(void)
{
    opts o = { 0 };
    char err[512] = "";
    CHECK(write_checkpoint(&o));
    int rc = pn_rife_convert(PKL, OUT, err, sizeof(err));
    if (rc) printf("  err: %s\n", err);
    CHECK(rc == 0);
    CHECK(pn_rife_convert(PKL, OUT2, err, sizeof(err)) == 0);
    CHECK(file_equal(OUT, OUT2));
    pn_gguf_file *g = pn_gguf_open(OUT);
    CHECK(g != NULL);
    if (!g) return;
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    CHECK(g->n_tensors == PN_RIFE_TENSORS);
    for (int t = 0; t < PN_RIFE_TENSORS && t < (int)g->n_tensors; t++) {
        pn_gguf_tensor_info *ti = &g->tensors[t];
        int ok = ti->name.len == strlen(spec[t].name) && memcmp(ti->name.data, spec[t].name, ti->name.len) == 0 &&
                 ti->type == GGUF_QUANT_F32 && ti->n_dims == (uint32_t)spec[t].ndim;
        for (int d = 0; ok && d < spec[t].ndim; d++)
            ok = ti->dims[d] == (uint64_t)spec[t].shape[spec[t].ndim - 1 - d];
        const float *v = pn_gguf_tensor_data(g, spec[t].name);
        for (int64_t e = 0; ok && v && e < pn_rife_numel(&spec[t]); e++)
            ok = v[e] == value_of(t, e);
        if (!ok || !v) printf("  tensor %d (%s) wrong\n", t, spec[t].name);
        CHECK(ok && v);
    }
    const char *arch = pn_gguf_get_str(g, "general.architecture");
    CHECK(arch && strcmp(arch, "rife") == 0);
    const char *ver = pn_gguf_get_str(g, "rife.version");
    CHECK(ver && strcmp(ver, "4.25") == 0);
    CHECK(pn_gguf_get_u32(g, "rife.pad_to", 0) == 64);
    pn_gguf_arr *sl = pn_gguf_get_arr(g, "rife.scale_list"), *bc = pn_gguf_get_arr(g, "rife.block_channels");
    CHECK(sl && sl->n == 5 && ((int32_t *)sl->data)[0] == 16 && ((int32_t *)sl->data)[4] == 1);
    CHECK(bc && bc->n == 5 && ((int32_t *)bc->data)[0] == 192 && ((int32_t *)bc->data)[4] == 32);
    const char *sha = pn_gguf_get_str(g, "rife.source.sha256");
    CHECK(sha && strlen(sha) == 64);
    test_bind(g);
    pn_gguf_close(g);
}

/* The official checkpoint's training-only modules are left out: the same 158 tensors, the same bytes. */
static void test_training_only(void)
{
    opts o = { 0 };
    o.training = 1;
    char err[512] = "";
    CHECK(write_checkpoint(&o));
    int rc = pn_rife_convert(PKL, OUT, err, sizeof(err));
    if (rc) printf("  err: %s\n", err);
    CHECK(rc == 0);
    pn_gguf_file *g = rc == 0 ? pn_gguf_open(OUT) : NULL;
    CHECK(g != NULL);
    if (!g) return;
    CHECK(g->n_tensors == PN_RIFE_TENSORS);
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    for (int t = 0; t < PN_RIFE_TENSORS; t++) {
        const float *v = pn_gguf_tensor_data(g, spec[t].name);
        int ok = v != NULL;
        for (int64_t e = 0; ok && e < pn_rife_numel(&spec[t]); e++)
            ok = v[e] == value_of(t, e);
        CHECK(ok);
    }
    CHECK(pn_gguf_tensor_data(g, "teacher.conv0.0.0.weight") == NULL);
    pn_gguf_close(g);
}

static void refused(const opts *o, const char *want)
{
    char err[512] = "";
    CHECK(write_checkpoint(o));
    unlink(OUT);
    int rc = pn_rife_convert(PKL, OUT, err, sizeof(err));
    CHECK(rc != 0);
    if (!strstr(err, want)) printf("  err \"%s\" lacks \"%s\"\n", err, want);
    CHECK(strstr(err, want) != NULL);
    CHECK(access(OUT, F_OK) != 0);
}

int main(void)
{
    test_good();
    opts o = { 0 };
    o.drop_last = 1; refused(&o, "157 tensors"); o.drop_last = 0;
    o.bad_shape = 1; refused(&o, "block2.lastconv.0.weight has the wrong shape"); o.bad_shape = 0;
    o.half = 1; refused(&o, "encode.cnn0.bias is not f32"); o.half = 0;
    o.extra_global = 1; refused(&o, "blocked GLOBAL torch.nn.Conv2d"); o.extra_global = 0;
    test_training_only();
    o.unknown = 1; refused(&o, "159 tensors"); o.unknown = 0;
    o.training = o.unknown = 1; refused(&o, "159 tensors besides 2 training-only"); o.training = o.unknown = 0;
    unlink(PKL); unlink(OUT); unlink(OUT2);
    printf("%s (%d failures)\n", failures ? "FAIL test_rife_convert" : "ok test_rife_convert", failures);
    return failures ? 1 : 0;
}
