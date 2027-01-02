/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_torch_zip.c
 * @brief  The torch .pt reader on archives built here (a stored-zip writer and hand-assembled
 *         pickles, the opcodes torch.save emits): nested state dicts flattened with dtype,
 *         shape, offset and data checked; _rebuild_parameter; memo reuse; non-contiguous
 *         strides flagged; scalars kept. Malicious pickles must be refused with the offending
 *         global named: os.system via GLOBAL and STACK_GLOBAL, builtins.eval, posix.system
 *         hidden after valid entries, REDUCE on a storage type, an unknown opcode; also a
 *         storage too small for its tensor, a legacy file and a truncated zip.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/convert/torch_zip.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

/* ---- byte builder ------------------------------------------------------------------------- */

typedef struct {
    uint8_t *d;
    size_t n, cap;
} bb;

static void put(bb *b, const void *p, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        b->d = realloc(b->d, b->cap);
    }
    memcpy(b->d + b->n, p, n);
    b->n += n;
}

static void put1(bb *b, uint8_t v)
{
    put(b, &v, 1);
}

static void put_le(bb *b, uint64_t v, int n)
{
    for (int i = 0; i < n; i++)
        put1(b, (uint8_t)(v >> (8 * i)));
}

/* ---- pickle pieces ------------------------------------------------------------------------ */

static void p_str(bb *p, const char *s)
{
    put1(p, 'X');
    put_le(p, strlen(s), 4);
    put(p, s, strlen(s));
}

static void p_global(bb *p, const char *mod, const char *name)
{
    put1(p, 'c');
    put(p, mod, strlen(mod));
    put1(p, '\n');
    put(p, name, strlen(name));
    put1(p, '\n');
}

static void p_int(bb *p, int v)
{
    put1(p, 'K');
    put1(p, (uint8_t)v);
}

/* _rebuild_tensor_v2(storage(key, numel), offset, shape, stride, False, OrderedDict()) */
static void p_tensor(bb *p, const char *storage_type, const char *key, int numel, int offset, int ndim,
                     const int *shape, const int *stride)
{
    p_global(p, "torch._utils", "_rebuild_tensor_v2");
    put1(p, '(');
    put1(p, '(');
    p_str(p, "storage");
    p_global(p, "torch", storage_type);
    p_str(p, key);
    p_str(p, "cpu");
    p_int(p, numel);
    put1(p, 't');
    put1(p, 'Q');
    p_int(p, offset);
    put1(p, '(');
    for (int i = 0; i < ndim; i++)
        p_int(p, shape[i]);
    put1(p, 't');
    put1(p, '(');
    for (int i = 0; i < ndim; i++)
        p_int(p, stride[i]);
    put1(p, 't');
    put1(p, 0x89);
    p_global(p, "collections", "OrderedDict");
    put1(p, ')');
    put1(p, 'R');
    put1(p, 't');
    put1(p, 'R');
}

/* ---- zip writer (stored entries) ---------------------------------------------------------- */

typedef struct {
    const char *name;
    const void *data;
    size_t len;
} zentry;

static bb make_zip(const zentry *e, int n)
{
    bb z = { 0 }, cd = { 0 };
    size_t offsets[16];

    for (int i = 0; i < n; i++) {
        offsets[i] = z.n;
        put_le(&z, 0x04034b50u, 4);
        put_le(&z, 20, 2); put_le(&z, 0, 2); put_le(&z, 0, 2); put_le(&z, 0, 4);
        put_le(&z, 0, 4); put_le(&z, e[i].len, 4); put_le(&z, e[i].len, 4);
        put_le(&z, strlen(e[i].name), 2); put_le(&z, 0, 2);
        put(&z, e[i].name, strlen(e[i].name));
        put(&z, e[i].data, e[i].len);
    }
    for (int i = 0; i < n; i++) {
        put_le(&cd, 0x02014b50u, 4);
        put_le(&cd, 20, 2); put_le(&cd, 20, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 4);
        put_le(&cd, 0, 4); put_le(&cd, e[i].len, 4); put_le(&cd, e[i].len, 4);
        put_le(&cd, strlen(e[i].name), 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2); put_le(&cd, 0, 2);
        put_le(&cd, 0, 2); put_le(&cd, 0, 4); put_le(&cd, offsets[i], 4);
        put(&cd, e[i].name, strlen(e[i].name));
    }
    {
        size_t cd_off = z.n;
        put(&z, cd.d, cd.n);
        put_le(&z, 0x06054b50u, 4);
        put_le(&z, 0, 2); put_le(&z, 0, 2); put_le(&z, (uint64_t)n, 2); put_le(&z, (uint64_t)n, 2);
        put_le(&z, cd.n, 4); put_le(&z, cd_off, 4); put_le(&z, 0, 2);
    }
    free(cd.d);
    return z;
}

static float STORE0[12], STORE1[4];
static uint16_t STORE2[3];

/* {'enc': {'w': f32 [3,4] (memo'd as 1), 'b': f32 view [2] at offset 2 of storage 1},
 *  'p': Parameter(f16 [3]), 'wT': storage 0 seen as [4,3] with strides (1,4), 'n': 7, 'r': 0.5} */
static bb valid_pickle(void)
{
    bb p = { 0 };
    int s34[2] = { 3, 4 }, st34[2] = { 4, 1 }, s2[1] = { 2 }, st1[1] = { 1 }, s3[1] = { 3 };
    int s43[2] = { 4, 3 }, st43[2] = { 1, 4 };

    put1(&p, 0x80); put1(&p, 2);
    put1(&p, '}'); put1(&p, 'q'); put1(&p, 0);
    put1(&p, '(');
    p_str(&p, "enc");
    put1(&p, '}');
    put1(&p, '(');
    p_str(&p, "w");
    p_tensor(&p, "FloatStorage", "0", 12, 0, 2, s34, st34);
    put1(&p, 'q'); put1(&p, 1);
    p_str(&p, "b");
    p_tensor(&p, "FloatStorage", "1", 4, 2, 1, s2, st1);
    put1(&p, 'u');
    p_str(&p, "p");
    p_global(&p, "torch._utils", "_rebuild_parameter");
    put1(&p, '(');
    p_tensor(&p, "HalfStorage", "2", 3, 0, 1, s3, st1);
    put1(&p, 0x88);
    p_global(&p, "collections", "OrderedDict");
    put1(&p, ')');
    put1(&p, 'R');
    put1(&p, 't');
    put1(&p, 'R');
    p_str(&p, "wT");
    p_tensor(&p, "FloatStorage", "0", 12, 0, 2, s43, st43);
    p_str(&p, "n");
    p_int(&p, 7);
    p_str(&p, "r");
    put1(&p, 'G');
    { uint8_t half[8] = { 0x3f, 0xe0, 0, 0, 0, 0, 0, 0 }; put(&p, half, 8); }
    put1(&p, 'u');
    put1(&p, '.');
    return p;
}

/* The reader points into a zip's buffer: the zips stay alive (reachable) to the end of the run. */
static uint8_t *g_kept_zips[64];
static int g_kept_n = 0;

static pn_tz_file *open_with(const bb *pkl, int storage0_bytes, char *err)
{
    zentry e[4] = {
        { "model/data.pkl", pkl->d, pkl->n },
        { "model/data/0", STORE0, (size_t)storage0_bytes },
        { "model/data/1", STORE1, sizeof(STORE1) },
        { "model/data/2", STORE2, sizeof(STORE2) },
    };
    bb z = make_zip(e, 4);

    g_kept_zips[g_kept_n++ % 64] = z.d;
    return pn_tz_open_mem(z.d, z.n, err, 256);
}

static void check_valid(void)
{
    char err[256] = "";
    bb pkl = valid_pickle();
    pn_tz_file *f;
    const pn_tz_tensor *w, *b, *p, *wt;

    for (int i = 0; i < 12; i++)
        STORE0[i] = (float)i;
    for (int i = 0; i < 4; i++)
        STORE1[i] = 100.0f + i;
    STORE2[0] = 0x3C00;
    f = open_with(&pkl, sizeof(STORE0), err);
    CHECK(f != NULL, "valid archive opens: %s", err);
    if (!f)
        return;
    CHECK(pn_tz_tensor_count(f) == 4, "4 tensors (got %zu)", pn_tz_tensor_count(f));
    w = pn_tz_find(f, "enc.w");
    b = pn_tz_find(f, "enc.b");
    p = pn_tz_find(f, "p");
    wt = pn_tz_find(f, "wT");
    CHECK(w && w->dtype == PN_TZ_F32 && w->ndim == 2 && w->shape[0] == 3 && w->shape[1] == 4 &&
          w->contiguous && w->nbytes == 48 && ((const float *)w->data)[5] == 5.0f, "enc.w");
    CHECK(b && b->numel == 2 && ((const float *)b->data)[0] == 102.0f, "enc.b view at offset 2");
    CHECK(p && p->dtype == PN_TZ_F16 && ((const uint16_t *)p->data)[0] == 0x3C00, "parameter f16");
    CHECK(wt && !wt->contiguous, "transposed view flagged non-contiguous");
    CHECK(pn_tz_scalar_count(f) == 2 && pn_tz_scalar_at(f, 0)->i == 7 &&
          pn_tz_scalar_at(f, 1)->kind == PN_TZ_SCALAR_FLOAT && pn_tz_scalar_at(f, 1)->f == 0.5,
          "scalars kept");
    pn_tz_close(f);
    f = open_with(&pkl, 40, err);
    CHECK(f == NULL && strstr(err, "past its storage"), "storage too small refused: %s", err);
    pn_tz_close(f);
    free(pkl.d);
}

static void expect_refused(const char *what, bb *pkl, const char *needle)
{
    char err[256] = "";
    pn_tz_file *f = open_with(pkl, sizeof(STORE0), err);

    CHECK(f == NULL, "%s must be refused", what);
    CHECK(strstr(err, needle) != NULL, "%s: reason names \"%s\" (got \"%s\")", what, needle, err);
    pn_tz_close(f);
    free(pkl->d);
}

static void check_malicious(void)
{
    bb p = { 0 };

    put1(&p, 0x80); put1(&p, 2);
    p_global(&p, "os", "system");
    p_str(&p, "echo pwned");
    put1(&p, 0x85);
    put1(&p, 'R');
    put1(&p, '.');
    expect_refused("GLOBAL os.system", &p, "os.system");

    memset(&p, 0, sizeof(p));
    put1(&p, 0x80); put1(&p, 4);
    p_str(&p, "os");
    p_str(&p, "system");
    put1(&p, 0x93);
    p_str(&p, "id");
    put1(&p, 0x85);
    put1(&p, 'R');
    put1(&p, '.');
    expect_refused("STACK_GLOBAL os.system", &p, "os.system");

    memset(&p, 0, sizeof(p));
    put1(&p, 0x80); put1(&p, 2);
    p_global(&p, "builtins", "eval");
    p_str(&p, "1+1");
    put1(&p, 0x85);
    put1(&p, 'R');
    put1(&p, '.');
    expect_refused("builtins.eval", &p, "builtins.eval");

    memset(&p, 0, sizeof(p));
    {
        int s1[1] = { 2 }, st1[1] = { 1 };
        put1(&p, 0x80); put1(&p, 2);
        put1(&p, '}');
        put1(&p, '(');
        p_str(&p, "ok");
        p_tensor(&p, "FloatStorage", "1", 4, 0, 1, s1, st1);
        p_str(&p, "evil");
        p_global(&p, "posix", "system");
        p_str(&p, "rm -rf ~");
        put1(&p, 0x85);
        put1(&p, 'R');
        put1(&p, 'u');
        put1(&p, '.');
    }
    expect_refused("posix.system after a valid tensor", &p, "posix.system");

    memset(&p, 0, sizeof(p));
    put1(&p, 0x80); put1(&p, 2);
    p_global(&p, "torch", "FloatStorage");
    put1(&p, ')');
    put1(&p, 'R');
    put1(&p, '.');
    expect_refused("calling a storage type", &p, "storage types cannot be called");

    memset(&p, 0, sizeof(p));
    put1(&p, 0x80); put1(&p, 2);
    put1(&p, 'i');               /* INST: builds arbitrary objects */
    put1(&p, '.');
    expect_refused("INST opcode", &p, "unsupported pickle opcode: 0x69");
}

static void check_bad_files(void)
{
    char err[256] = "";
    uint8_t legacy[64] = { 0x80, 0x02, 0x8a, 0x0a };
    bb pkl = valid_pickle();
    zentry e[1] = { { "model/data.pkl", pkl.d, pkl.n } };
    bb z = make_zip(e, 1);

    CHECK(pn_tz_open_mem(legacy, sizeof(legacy), err, sizeof(err)) == NULL && strstr(err, "legacy"),
          "legacy file refused: %s", err);
    CHECK(pn_tz_open_mem(z.d, z.n - 30, err, sizeof(err)) == NULL, "truncated zip refused: %s", err);
    CHECK(pn_tz_open_mem(z.d, z.n, err, sizeof(err)) == NULL && strstr(err, "missing"),
          "missing storage entry refused: %s", err);
    CHECK(pn_tz_open("/nonexistent/x.pt", err, sizeof(err)) == NULL, "missing file");
    free(z.d);
    free(pkl.d);
}

int main(void)
{
    check_valid();
    check_malicious();
    check_bad_files();
    return check_report("test_torch_zip");
}
