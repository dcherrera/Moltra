/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_dit.c
 * @brief  The ACE-Step DiT on a tiny synthetic `acestep-dit` GGUF (BF16 weights, 2 layers: sliding then full, GQA
 *         4/2 x 8, odd T so the frame pad is used) against a plain double-precision reference written from the
 *         layer math: Conv1d / ConvTranspose1d patches, both time embeddings, AdaLN chunk order, q/k norms, NEOX
 *         RoPE, the +-window mask, cross-attention with k-norm and no RoPE, SwiGLU, gated residuals. Also the stage
 *         dump names, the loader's refusals and a kept .ingot running bit-identical to the plain GGUF.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ingot/container/ingot_writer.h"
#include "tt/convert/ft_gguf_write.h"

#include "../src/formats/gguf_kv_write.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/models/acestep_dit.h"
#include "../src/models/acestep_wload.h"

#define H 32
#define FF 48
#define NH 4
#define NKV 2
#define HD 8
#define NL 2
#define IN 12
#define OUT 4
#define WIN 2
#define ED 16
#define NT 9
#define NS 5
#define ER 6
#define MAXT 64

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static unsigned seed = 7u;
static float rnd(float scale)
{
    seed = seed * 1664525u + 1013904223u;
    return ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}

static uint16_t to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static double from_bf16(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* The tensors of the tiny model, kept as doubles for the reference. */
typedef struct {
    char name[MAXT][80];
    uint16_t *bf[MAXT];
    double *val[MAXT];
    ft_gguf_write_tensor t[MAXT];
    int n;
} model_t;

static model_t M;

/* A BF16 tensor of the given HF shape (outermost first; GGUF dims reversed); value = offset + rnd(scale). */
static void add(const char *name, int d0, int d1, int d2, float offset, float scale)
{
    const int nd = d2 ? 3 : d1 ? 2 : 1, n = d0 * (d1 ? d1 : 1) * (d2 ? d2 : 1);
    int i = M.n++;
    snprintf(M.name[i], sizeof(M.name[i]), "%s", name);
    M.bf[i] = malloc(sizeof(uint16_t) * n);
    M.val[i] = malloc(sizeof(double) * n);
    for (int k = 0; k < n; k++) {
        M.bf[i][k] = to_bf16(offset + rnd(scale));
        M.val[i][k] = from_bf16(M.bf[i][k]);
    }
    uint64_t dims[4] = { 0 };
    const int hf[3] = { d0, d1, d2 };
    for (int k = 0; k < nd; k++)
        dims[k] = (uint64_t)hf[nd - 1 - k];
    M.t[i] = (ft_gguf_write_tensor){ M.name[i], (uint32_t)nd, { dims[0], dims[1], dims[2], 0 }, 30, M.bf[i],
                                     (uint64_t)n * 2, NULL, NULL };
}

static const double *V(const char *fmt, int l)
{
    char name[80];
    snprintf(name, sizeof(name), fmt, l);
    for (int i = 0; i < M.n; i++)
        if (strcmp(M.name[i], name) == 0)
            return M.val[i];
    printf("no tensor %s\n", name);
    exit(2);
}

static void build_model(void)
{
    const char *te[2] = { "decoder.time_embed", "decoder.time_embed_r" };
    char n[80];
    for (int b = 0; b < 2; b++) {
        snprintf(n, sizeof(n), "%s.linear_1.weight", te[b]), add(n, H, 256, 0, 0, 0.1f);
        snprintf(n, sizeof(n), "%s.linear_1.bias", te[b]), add(n, H, 0, 0, 0, 0.1f);
        snprintf(n, sizeof(n), "%s.linear_2.weight", te[b]), add(n, H, H, 0, 0, 0.2f);
        snprintf(n, sizeof(n), "%s.linear_2.bias", te[b]), add(n, H, 0, 0, 0, 0.1f);
        snprintf(n, sizeof(n), "%s.time_proj.weight", te[b]), add(n, 6 * H, H, 0, 0, 0.2f);
        snprintf(n, sizeof(n), "%s.time_proj.bias", te[b]), add(n, 6 * H, 0, 0, 0, 0.1f);
    }
    add("decoder.proj_in.1.weight", H, IN, 2, 0, 0.3f);
    add("decoder.proj_in.1.bias", H, 0, 0, 0, 0.1f);
    add("decoder.condition_embedder.weight", H, ED, 0, 0, 0.3f);
    add("decoder.condition_embedder.bias", H, 0, 0, 0, 0.1f);
    for (int l = 0; l < NL; l++) {
        const char *at[2] = { "self_attn", "cross_attn" };
        for (int a = 0; a < 2; a++) {
            snprintf(n, sizeof(n), "decoder.layers.%d.%s_norm.weight", l, at[a]), add(n, H, 0, 0, 1, 0.2f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.q_proj.weight", l, at[a]), add(n, NH * HD, H, 0, 0, 0.25f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.k_proj.weight", l, at[a]), add(n, NKV * HD, H, 0, 0, 0.25f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.v_proj.weight", l, at[a]), add(n, NKV * HD, H, 0, 0, 0.25f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.o_proj.weight", l, at[a]), add(n, H, NH * HD, 0, 0, 0.25f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.q_norm.weight", l, at[a]), add(n, HD, 0, 0, 1, 0.3f);
            snprintf(n, sizeof(n), "decoder.layers.%d.%s.k_norm.weight", l, at[a]), add(n, HD, 0, 0, 1, 0.3f);
        }
        snprintf(n, sizeof(n), "decoder.layers.%d.mlp_norm.weight", l), add(n, H, 0, 0, 1, 0.2f);
        snprintf(n, sizeof(n), "decoder.layers.%d.mlp.gate_proj.weight", l), add(n, FF, H, 0, 0, 0.25f);
        snprintf(n, sizeof(n), "decoder.layers.%d.mlp.up_proj.weight", l), add(n, FF, H, 0, 0, 0.25f);
        snprintf(n, sizeof(n), "decoder.layers.%d.mlp.down_proj.weight", l), add(n, H, FF, 0, 0, 0.25f);
        snprintf(n, sizeof(n), "decoder.layers.%d.scale_shift_table", l), add(n, 1, 6, H, 0, 0.3f);
    }
    add("decoder.norm_out.weight", H, 0, 0, 1, 0.2f);
    add("decoder.scale_shift_table", 1, 2, H, 0, 0.3f);
    add("decoder.proj_out.1.weight", H, OUT, 2, 0, 0.3f);
    add("decoder.proj_out.1.bias", OUT, 0, 0, 0, 0.1f);
}

static int write_model(const char *path, const char *arch)
{
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
    const char *keys[] = { "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
                           "head_dim", "num_hidden_layers", "in_channels", "audio_acoustic_hidden_dim",
                           "patch_size", "sliding_window" };
    const int vals[] = { H, FF, NH, NKV, HD, NL, IN, OUT, 2, WIN };
    for (int i = 0; i < 10; i++) {
        char k[80];
        snprintf(k, sizeof(k), "acestep.%s", keys[i]);
        ft_gguf_kv_add_u32(&kv, k, (uint32_t)vals[i]);
    }
    ft_gguf_kv_add_f32(&kv, "acestep.rms_norm_eps", 1e-6f);
    ft_gguf_kv_add_f32(&kv, "acestep.rope_theta", 1000000.0f);
    const int32_t sliding[NL] = { 1, 0 };
    pn_gguf_kv_add_arr(&kv, "acestep.sliding_layers", GGUF_TYPE_INT32, sliding, NL);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, M.t, (uint32_t)M.n, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

#include "acestep_ref_ops.inc"
#include "acestep_dit_ref.inc"

static int n_dumps, saw_layer0, saw_last, saw_q;
static void on_dump(const char *name, const float *d, int rows, int cols, void *user)
{
    (void)d, (void)user;
    n_dumps++;
    saw_layer0 |= strcmp(name, "hidden_after_layer0") == 0 && rows == NS && cols == H;
    saw_last |= strcmp(name, "hidden_after_layer1") == 0;
    saw_q |= strcmp(name, "layer0_q_after_rope") == 0 && rows == NH && cols == HD;
}

static void test_forward(const char *path)
{
    pn_gguf_file *f = pn_gguf_open(path);
    CHECK(f != NULL, "open %s", path);
    if (!f)
        return;
    pn_ace_dit m;
    CHECK(pn_ace_dit_load(&m, f, pn_dit_ops_cpu(1)) == 0, "load");
    float x[NT * IN], enc[ER * ED], v[NT * OUT];
    double want[NT * OUT];
    for (int i = 0; i < NT * IN; i++)
        x[i] = rnd(1.0f);
    for (int i = 0; i < ER * ED; i++)
        enc[i] = rnd(1.0f);
    pn_ace_dit_cond c;
    pn_ace_dit_run r;
    CHECK(pn_ace_dit_cond_build(&m, enc, ER, &c) == 0, "cond");
    CHECK(pn_ace_dit_run_init(&m, NT, &r) == 0 && r.S == NS, "run init (NS %d)", r.S);
    const float ts[3] = { 1.0f, 0.5f, 0.3f };
    for (int k = 0; k < 3; k++) {
        CHECK(pn_ace_dit_forward(&m, &c, &r, x, ts[k], v, k == 0 ? on_dump : NULL, NULL) == 0, "forward");
        ref_forward(x, enc, ts[k], want);
        double err = 0, mag = 0;
        for (int i = 0; i < NT * OUT; i++) {
            err = fmax(err, fabs(v[i] - want[i]));
            mag = fmax(mag, fabs(want[i]));
        }
        CHECK(err <= 2e-5 * fmax(1.0, mag), "t %.2f: max error %.3g (magnitude %.3g)", ts[k], err, mag);
    }
    CHECK(saw_layer0 && saw_last && saw_q && n_dumps >= 14, "dumps: %d (layer0 %d last %d q %d)", n_dumps,
          saw_layer0, saw_last, saw_q);
    pn_ace_dit_run_free(&m, &r);
    pn_ace_dit_cond_free(&m, &c);
    pn_ace_dit_free(&m);
    pn_gguf_close(f);
}

/* One DiT forward of the file at `path` (opened as the oracle opens it) into v; 0 or -1. */
static int forward_file(const char *path, const float *x, const float *enc, float *v, int *coded)
{
    pn_gguf_file *f = pn_ace_open_gguf(path, 2);
    pn_ace_dit m;
    if (!f || pn_ace_dit_load(&m, f, pn_dit_ops_cpu(1)) != 0) {
        if (f)
            pn_gguf_close(f);
        return -1;
    }
    *coded = pn_gguf_is_coded(f);
    pn_ace_dit_cond c;
    pn_ace_dit_run r;
    int rc = -1;
    if (pn_ace_dit_cond_build(&m, enc, ER, &c) == 0) {
        if (pn_ace_dit_run_init(&m, NT, &r) == 0) {
            rc = pn_ace_dit_forward(&m, &c, &r, x, 0.5f, v, NULL, NULL);
            pn_ace_dit_run_free(&m, &r);
        }
        pn_ace_dit_cond_free(&m, &c);
    }
    pn_ace_dit_free(&m);
    pn_gguf_close(f);
    return rc;
}

/* The kept .ingot of the same file loads and runs bit-identical to the plain GGUF. */
static void test_ingot(const char *dir, const char *path)
{
    char ip[256];
    snprintf(ip, sizeof(ip), "%s/tiny.gguf.ingot", dir);
    ingot_encode_options opt = { .threads = 2 };
    ingot_encode_stats st;
    CHECK(ingot_encode_file(path, ip, &opt, &st) == 0, "ingot encode");
    float x[NT * IN], enc[ER * ED], a[NT * OUT], b[NT * OUT];
    for (int i = 0; i < NT * IN; i++)
        x[i] = rnd(1.0f);
    for (int i = 0; i < ER * ED; i++)
        enc[i] = rnd(1.0f);
    int ca = 1, cb = 0;
    CHECK(forward_file(path, x, enc, a, &ca) == 0 && !ca, "plain forward");
    CHECK(forward_file(ip, x, enc, b, &cb) == 0 && cb, "ingot forward (coded %d)", cb);
    CHECK(memcmp(a, b, sizeof(a)) == 0, "ingot forward differs from the plain GGUF");
}

static void test_refusals(const char *dir)
{
    char path[256];
    snprintf(path, sizeof(path), "%s/wrong_arch.gguf", dir);
    CHECK(write_model(path, "qwen3") == 0, "write");
    pn_gguf_file *f = pn_gguf_open(path);
    pn_ace_dit m;
    CHECK(f && pn_ace_dit_load(&m, f, pn_dit_ops_cpu(1)) == -1, "wrong architecture accepted");
    if (f)
        pn_gguf_close(f);
    /* a wrong shape: proj_in with in / out channels swapped */
    for (int i = 0; i < M.n; i++)
        if (strcmp(M.name[i], "decoder.proj_in.1.weight") == 0) {
            uint64_t t0 = M.t[i].dims[1];
            M.t[i].dims[1] = M.t[i].dims[2];
            M.t[i].dims[2] = t0;
        }
    snprintf(path, sizeof(path), "%s/bad_shape.gguf", dir);
    CHECK(write_model(path, "acestep-dit") == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_dit_load(&m, f, pn_dit_ops_cpu(1)) == -1, "bad proj_in shape accepted");
    if (f)
        pn_gguf_close(f);
}

int main(void)
{
    const char *dir = "build/test_acestep_dit";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    build_model();
    char path[256];
    snprintf(path, sizeof(path), "%s/tiny.gguf", dir);
    if (write_model(path, "acestep-dit") != 0) {
        printf("test_acestep_dit: cannot write %s\n", path);
        return 1;
    }
    test_forward(path);
    test_refusals(dir);
    test_ingot(dir, path);
    if (failures) {
        printf("test_acestep_dit: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_dit: all passed\n");
    return 0;
}
