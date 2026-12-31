/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_cond.c
 * @brief  The ACE-Step condition encoder on a tiny synthetic `acestep-dit` GGUF (lyric and timbre encoders of 2
 *         bidirectional Qwen3 layers each, sliding then full, GQA 4/2 x 8; text projector; silence latent) against
 *         a plain double-precision reference: packing order lyric / timbre (first position) / text, the silence
 *         default for the timbre input, an explicit reference, the lyric token lookup, the loader's refusals, the
 *         FSQ tokenizer (pooler on CLS + pool frames, silence padding, tanh and round-half-up), and the edit modes'
 *         contexts, splices and extend padding.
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

#include "tt/convert/ft_gguf_write.h"

#include "../src/formats/gguf_kv_write.h"
#include "../src/models/acestep_cond.h"
#include "../src/models/acestep_fsq.h"
#include "../src/models/acestep_modes.h"

#define H 32
#define FF 48
#define NH 4
#define NKV 2
#define HD 8
#define WIN 2
#define TD 12
#define TB 4
#define TF 5
#define SF 9
#define NLAYER 2
#define NTXT 4
#define NLYR 6
#define VOC 10
#define POOL 3
#define MAXT 160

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

static unsigned seed = 5u;
static float rnd(float scale)
{
    seed = seed * 1664525u + 1013904223u;
    return ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}

typedef struct {
    char name[MAXT][96];
    void *raw[MAXT];
    double *val[MAXT];
    ft_gguf_write_tensor t[MAXT];
    int n;
} model_t;
static model_t M, TE;

/* A tensor of HF shape (outermost first) d0 x d1, BF16 (or F32 when f32). */
static void add(model_t *m, const char *name, int d0, int d1, int f32, float offset, float scale)
{
    const int nd = d1 ? 2 : 1, n = d0 * (d1 ? d1 : 1);
    int i = m->n++;
    snprintf(m->name[i], sizeof(m->name[i]), "%s", name);
    m->raw[i] = malloc((size_t)n * 4);
    m->val[i] = malloc(sizeof(double) * n);
    for (int k = 0; k < n; k++) {
        float f = offset + rnd(scale);
        uint32_t u;
        memcpy(&u, &f, 4);
        if (!f32) {
            u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
            memcpy(&f, &u, 4);
            ((uint16_t *)m->raw[i])[k] = (uint16_t)(u >> 16);
        } else {
            ((float *)m->raw[i])[k] = f;
        }
        m->val[i][k] = f;
    }
    m->t[i] = (ft_gguf_write_tensor){ m->name[i], (uint32_t)nd, { (uint64_t)(d1 ? d1 : d0), d1 ? (uint64_t)d0 : 0, 0, 0 },
                                      f32 ? 0u : 30u, m->raw[i], (uint64_t)n * (f32 ? 4 : 2), NULL, NULL };
}

static const double *V(const char *fmt, int l)
{
    char name[96];
    snprintf(name, sizeof(name), fmt, l);
    for (int i = 0; i < M.n; i++)
        if (strcmp(M.name[i], name) == 0)
            return M.val[i];
    printf("no tensor %s\n", name);
    exit(2);
}

static void add_encoder(const char *p, int in_dim)
{
    char n[96];
    snprintf(n, sizeof(n), "%s.embed_tokens.weight", p), add(&M, n, H, in_dim, 0, 0, 0.3f);
    snprintf(n, sizeof(n), "%s.embed_tokens.bias", p), add(&M, n, H, 0, 0, 0, 0.1f);
    for (int l = 0; l < NLAYER; l++) {
#define L(sfx, d0, d1, off, sc) snprintf(n, sizeof(n), "%s.layers.%d." sfx, p, l), add(&M, n, d0, d1, 0, off, sc)
        L("input_layernorm.weight", H, 0, 1, 0.2f);
        L("self_attn.q_proj.weight", NH * HD, H, 0, 0.25f);
        L("self_attn.k_proj.weight", NKV * HD, H, 0, 0.25f);
        L("self_attn.v_proj.weight", NKV * HD, H, 0, 0.25f);
        L("self_attn.o_proj.weight", H, NH * HD, 0, 0.25f);
        L("self_attn.q_norm.weight", HD, 0, 1, 0.3f);
        L("self_attn.k_norm.weight", HD, 0, 1, 0.3f);
        L("post_attention_layernorm.weight", H, 0, 1, 0.2f);
        L("mlp.gate_proj.weight", FF, H, 0, 0.25f);
        L("mlp.up_proj.weight", FF, H, 0, 0.25f);
        L("mlp.down_proj.weight", H, FF, 0, 0.25f);
#undef L
    }
    snprintf(n, sizeof(n), "%s.norm.weight", p), add(&M, n, H, 0, 0, 1, 0.2f);
}

static int levels_last = 5;
static int write_model(const char *path, const char *arch)
{
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
    const char *keys[] = { "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
                           "head_dim", "sliding_window", "text_hidden_dim", "timbre_hidden_dim", "timbre_fix_frame",
                           "num_lyric_encoder_hidden_layers", "num_timbre_encoder_hidden_layers", "silence_frames",
                           "num_attention_pooler_hidden_layers", "pool_window_size", "audio_acoustic_hidden_dim" };
    const int vals[] = { H, FF, NH, NKV, HD, WIN, TD, TB, TF, NLAYER, NLAYER, SF, NLAYER, POOL, TB };
    for (int i = 0; i < 15; i++) {
        char k[96];
        snprintf(k, sizeof(k), "acestep.%s", keys[i]);
        ft_gguf_kv_add_u32(&kv, k, (uint32_t)vals[i]);
    }
    ft_gguf_kv_add_f32(&kv, "acestep.rms_norm_eps", 1e-6f);
    ft_gguf_kv_add_f32(&kv, "acestep.rope_theta", 1000000.0f);
    const int32_t levels[6] = { 8, 8, 8, 5, 5, levels_last };
    pn_gguf_kv_add_arr(&kv, "acestep.fsq_input_levels", GGUF_TYPE_INT32, levels, 6);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, M.t, (uint32_t)M.n, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

#include "acestep_ref_ops.inc"

/* The bidirectional Qwen3 layers of `p` (pre-norm attention + SwiGLU, even layers sliding) and its final norm, on
 * h[rows][H] in place. */
static void ref_layers(const char *p, double *h, int rows)
{
    char f[96];
    double n[16 * H], q[16 * NH * HD], k[16 * NKV * HD], v[16 * NKV * HD], att[16 * NH * HD];
    double g[16 * FF], u[16 * FF], o[16 * H];
    for (int l = 0; l < NLAYER; l++) {
#define W(sfx) (snprintf(f, sizeof(f), "%s.layers.%%d." sfx, p), V(f, l))
        memcpy(n, h, sizeof(double) * rows * H);
        ref_rms(n, rows, H, W("input_layernorm.weight"));
        ref_linear(n, rows, H, W("self_attn.q_proj.weight"), NULL, NH * HD, q);
        ref_linear(n, rows, H, W("self_attn.k_proj.weight"), NULL, NKV * HD, k);
        ref_linear(n, rows, H, W("self_attn.v_proj.weight"), NULL, NKV * HD, v);
        ref_heads(q, rows, NH, W("self_attn.q_norm.weight"), 1);
        ref_heads(k, rows, NKV, W("self_attn.k_norm.weight"), 1);
        ref_attn(q, rows, k, v, rows, l % 2 == 0 ? WIN : -1, att);
        ref_linear(att, rows, NH * HD, W("self_attn.o_proj.weight"), NULL, H, o);
        for (int i = 0; i < rows * H; i++)
            h[i] += o[i];
        memcpy(n, h, sizeof(double) * rows * H);
        ref_rms(n, rows, H, W("post_attention_layernorm.weight"));
        ref_linear(n, rows, H, W("mlp.gate_proj.weight"), NULL, FF, g);
        ref_linear(n, rows, H, W("mlp.up_proj.weight"), NULL, FF, u);
        for (int i = 0; i < rows * FF; i++)
            g[i] = silu(g[i]) * u[i];
        ref_linear(g, rows, FF, W("mlp.down_proj.weight"), NULL, H, o);
        for (int i = 0; i < rows * H; i++)
            h[i] += o[i];
#undef W
    }
    snprintf(f, sizeof(f), "%s.norm.weight", p);
    ref_rms(h, rows, H, V(f, 0));
}

/* An encoder: embed_tokens (+ bias), then ref_layers. */
static void ref_encoder(const char *p, const double *x, int rows, int in_dim, double *out)
{
    char f[96];
    snprintf(f, sizeof(f), "%s.embed_tokens.weight", p);
    const double *ew = V(f, 0);
    snprintf(f, sizeof(f), "%s.embed_tokens.bias", p);
    ref_linear(x, rows, in_dim, ew, V(f, 0), H, out);
    ref_layers(p, out, rows);
}

static void ref_encode(const float *text, const float *lyric, const float *timbre, int n_timbre, double *out)
{
    double x[16 * TD], tb[16 * H];
    for (int i = 0; i < NLYR * TD; i++)
        x[i] = lyric[i];
    ref_encoder("encoder.lyric_encoder", x, NLYR, TD, out);
    const double *sil = V("silence_latent", 0);
    for (int i = 0; i < n_timbre * TB; i++)
        x[i] = timbre ? timbre[i] : sil[i];
    ref_encoder("encoder.timbre_encoder", x, n_timbre, TB, tb);
    memcpy(out + NLYR * H, tb, sizeof(double) * H);
    for (int i = 0; i < NTXT * TD; i++)
        x[i] = text[i];
    ref_linear(x, NTXT, TD, V("encoder.text_projector.weight", 0), NULL, H, out + (NLYR + 1) * H);
}

static double max_err(const float *got, const double *want, int n, double *mag)
{
    double e = 0;
    *mag = 0;
    for (int i = 0; i < n; i++) {
        e = fmax(e, fabs(got[i] - want[i]));
        *mag = fmax(*mag, fabs(want[i]));
    }
    return e;
}

static void test_encode(pn_ace_cond *c)
{
    const int rows = pn_ace_cond_rows(NTXT, NLYR), n = rows * H;
    float text[NTXT * TD], lyric[NLYR * TD], ref[3 * TB], *out = malloc(sizeof(float) * n);
    double *want = malloc(sizeof(double) * n), mag;
    for (int i = 0; i < NTXT * TD; i++)
        text[i] = rnd(1.0f);
    for (int i = 0; i < NLYR * TD; i++)
        lyric[i] = rnd(1.0f);
    for (int i = 0; i < 3 * TB; i++)
        ref[i] = rnd(1.0f);
    CHECK(rows == NLYR + 1 + NTXT, "rows %d", rows);
    CHECK(pn_ace_cond_encode(c, text, NTXT, lyric, NLYR, NULL, 0, out, NULL, NULL) == 0, "encode (silence)");
    ref_encode(text, lyric, NULL, TF, want);
    double e = max_err(out, want, n, &mag);
    CHECK(e <= 2e-5 * fmax(1.0, mag), "silence timbre: max error %.3g (magnitude %.3g)", e, mag);
    CHECK(pn_ace_cond_encode(c, text, NTXT, lyric, NLYR, ref, 3, out, NULL, NULL) == 0, "encode (reference)");
    ref_encode(text, lyric, ref, 3, want);
    e = max_err(out, want, n, &mag);
    CHECK(e <= 2e-5 * fmax(1.0, mag), "reference timbre: max error %.3g (magnitude %.3g)", e, mag);
    free(out);
    free(want);
}

/* codes -> FSQ values (digits least significant first over [8, 8, 8, 5, 5, 5]) -> project_out -> embed -> + special
 * per patch -> layers over each code's patches -> proj_out. */
static void ref_detok(const int *codes, int n, double *out)
{
    static const int lv[6] = { 8, 8, 8, 5, 5, 5 };
    for (int i = 0; i < n; i++) {
        double fsq[6], qz[H], e[H], h[POOL * H];
        for (int d = 0, s = 1; d < 6; s *= lv[d], d++)
            fsq[d] = (double)((codes[i] / s) % lv[d]) / ((lv[d] - 1) / 2.0) - 1.0;
        ref_linear(fsq, 1, 6, V("tokenizer.quantizer.project_out.weight", 0), V("tokenizer.quantizer.project_out.bias", 0),
                   H, qz);
        ref_linear(qz, 1, H, V("detokenizer.embed_tokens.weight", 0), V("detokenizer.embed_tokens.bias", 0), H, e);
        const double *sp = V("detokenizer.special_tokens", 0);
        for (int p = 0; p < POOL; p++)
            for (int j = 0; j < H; j++)
                h[p * H + j] = e[j] + sp[p * H + j];
        ref_layers("detokenizer", h, POOL);
        ref_linear(h, POOL, H, V("detokenizer.proj_out.weight", 0), V("detokenizer.proj_out.bias", 0), TB,
                   out + (size_t)i * POOL * TB);
    }
}

static void test_detok(pn_ace_cond *c)
{
    const int codes[3] = { 0, 63999, 12345 }, rows = 3 * POOL;
    float hints[3 * POOL * TB], ctx[2 * 8 * TB];
    double want[3 * POOL * TB], mag;
    CHECK(pn_ace_cond_detok(c, codes, 3, hints, NULL, NULL) == 0, "detok");
    ref_detok(codes, 3, want);
    double e = max_err(hints, want, rows * TB, &mag);
    CHECK(e <= 2e-5 * fmax(1.0, mag), "detok: max error %.3g (magnitude %.3g)", e, mag);
    const int bad[1] = { 64000 };
    CHECK(pn_ace_cond_detok(c, bad, 1, hints, NULL, NULL) == -1, "code 64000 accepted");
    /* context: 8 frames, hints for the first 5, then the silence latent from its start (acestep.cpp
     * ops_build_context); mask 1 */
    CHECK(pn_ace_cond_context(c, hints, 5, 8, ctx) == 0, "context");
    const double *sil = V("silence_latent", 0);
    int ok = 1;
    for (int t = 0; t < 8; t++)
        for (int j = 0; j < TB; j++) {
            ok &= ctx[t * 2 * TB + j] == (t < 5 ? hints[t * TB + j] : (float)sil[(t - 5) * TB + j]);
            ok &= ctx[t * 2 * TB + TB + j] == 1.0f;
        }
    CHECK(ok, "context frames: hints then silence from frame 0, mask 1");
    CHECK(pn_ace_cond_context(c, NULL, 0, 8, ctx) == 0 && ctx[2 * TB * 7] == (float)sil[7 * TB], "context (silence)");
    CHECK(pn_ace_cond_context(c, NULL, 0, SF + 1, ctx) == -1, "context longer than the silence latent accepted");
}

/* The FSQ tokenizer, written out per group in doubles: projections, CLS first, the pooler layers, project_in on the
 * CLS row, tanh and round-half-up per dimension. */
static void ref_tokenize(const float *lat, int T, int *codes)
{
    static const int lv[6] = { 8, 8, 8, 5, 5, 5 };
    const double *sil = V("silence_latent", 0);
    const int G = (T + POOL - 1) / POOL;
    for (int g = 0; g < G; g++) {
        double f[POOL * TB], p[POOL * H], h[(POOL + 1) * H], raw[6];
        for (int i = 0; i < POOL * TB; i++) {
            const int t = g * POOL + i / TB, j = i % TB;
            f[i] = t < T ? lat[t * TB + j] : sil[(t - T) * TB + j];
        }
        ref_linear(f, POOL, TB, V("tokenizer.audio_acoustic_proj.weight", 0), V("tokenizer.audio_acoustic_proj.bias", 0),
                   H, p);
        ref_linear(p, POOL, H, V("tokenizer.attention_pooler.embed_tokens.weight", 0),
                   V("tokenizer.attention_pooler.embed_tokens.bias", 0), H, h + H);
        memcpy(h, V("tokenizer.attention_pooler.special_token", 0), sizeof(double) * H);
        ref_layers("tokenizer.attention_pooler", h, POOL + 1);
        ref_linear(h, 1, H, V("tokenizer.quantizer.project_in.weight", 0), V("tokenizer.quantizer.project_in.bias", 0), 6,
                   raw);
        int code = 0;
        for (int d = 0, s = 1; d < 6; s *= lv[d], d++) {
            int q = (int)floor((lv[d] - 1) * (tanh(raw[d]) + 1.0) / 2.0 + 0.5);
            q = q < 0 ? 0 : q >= lv[d] ? lv[d] - 1 : q;
            code += q * s;
        }
        codes[g] = code;
    }
}

static void test_tokenize(pn_ace_cond *c)
{
    float lat[7 * TB];
    for (int i = 0; i < 7 * TB; i++)
        lat[i] = rnd(2.0f);
    CHECK(c->has_tok, "the tokenizer did not load");
    for (int T = 6; T <= 7; T++) {  /* a multiple of the pool, and one padded with silence */
        int got[3] = { -1, -1, -1 }, want[3];
        const int n = pn_ace_cond_tokenize(c, lat, T, got);
        ref_tokenize(lat, T, want);
        CHECK(n == (T + POOL - 1) / POOL && memcmp(got, want, sizeof(int) * (size_t)n) == 0,
              "tokenize T %d: %d codes, [%d %d %d] want [%d %d %d]", T, n, got[0], got[1], got[2], want[0], want[1],
              want[2]);
    }
    int one;
    CHECK(pn_ace_cond_tokenize(c, lat, 0, &one) == -1, "no frames tokenized");
    const float lo[6] = { -9, -9, -9, -9, -9, -9 }, hi[6] = { 9, 9, 9, 9, 9, 9 }, mid[6] = { 0, 0, 0, 0, 0, 0 };
    CHECK(pn_ace_fsq_quantize(lo) == 0 && pn_ace_fsq_quantize(hi) == 63999, "quantizer ends");
    CHECK(pn_ace_fsq_quantize(mid) == 4 + 4 * 8 + 4 * 64 + 2 * 512 + 2 * 2560 + 2 * 12800, "quantizer middle (half up)");
}

/* Mode contexts: cover = the round trip of the source (mask 1); repaint = region silence with mask 1, the source with
 * mask 0 elsewhere; the silence latent past the source either way. */
static void test_mode_context(pn_ace_cond *c)
{
    enum { NS = 7, T = 8 };
    float src[NS * TB], ctx[T * 2 * TB], rt[3 * POOL * TB];
    int codes[3];
    for (int i = 0; i < NS * TB; i++)
        src[i] = rnd(1.5f);
    const double *sil = V("silence_latent", 0);
    CHECK(pn_ace_mode_context(c, PN_ACE_COVER, src, NS, T, 0, 0, ctx) == 0, "cover context");
    const int G = pn_ace_cond_tokenize(c, src, NS, codes);
    CHECK(G == 3 && pn_ace_cond_detok(c, codes, G, rt, NULL, NULL) == 0, "round trip");
    int ok = 1;
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TB; j++) {
            const float want = t < NS ? rt[t * TB + j] : (float)sil[t * TB + j];
            ok &= ctx[t * 2 * TB + j] == want && ctx[t * 2 * TB + TB + j] == 1.0f;
        }
    CHECK(ok, "cover: the round trip, then silence; mask 1");
    CHECK(pn_ace_mode_context(c, PN_ACE_REPAINT, src, NS, T, 2, 5, ctx) == 0, "repaint context");
    ok = 1;
    for (int t = 0; t < T; t++) {
        const int in = t >= 2 && t < 5;
        for (int j = 0; j < TB; j++) {
            const float want = in || t >= NS ? (float)sil[t * TB + j] : src[t * TB + j];
            ok &= ctx[t * 2 * TB + j] == want && ctx[t * 2 * TB + TB + j] == (in ? 1.0f : 0.0f);
        }
    }
    CHECK(ok, "repaint: region silence with mask 1, the source with mask 0");
    CHECK(pn_ace_mode_context(c, PN_ACE_TEXT2MUSIC, src, NS, T, 0, 0, ctx) == -1, "text2music has no source context");
    CHECK(pn_ace_mode_context(c, PN_ACE_REPAINT, NULL, 0, T, 0, 1, ctx) == -1, "repaint without a source");
}

/* Repaint splices keep the source outside the region; extend pads the source with silence and moves the region. */
static void test_splices(void)
{
    float x[6 * 2], s[4 * 2];
    for (int i = 0; i < 12; i++)
        x[i] = 100.0f + (float)i;
    for (int i = 0; i < 8; i++)
        s[i] = -(float)i;
    pn_ace_latent_splice(x, s, 4, 6, 2, 1, 3);  /* frames 0 and 3 from the source; 1, 2 kept; 4, 5 past it */
    CHECK(x[0] == 0.0f && x[1] == -1.0f && x[2] == 102.0f && x[5] == 105.0f && x[6] == -6.0f && x[7] == -7.0f &&
          x[8] == 108.0f && x[11] == 111.0f, "latent splice");
    float a[2 * 5], b[2 * 4];
    for (int i = 0; i < 10; i++)
        a[i] = 10.0f + (float)i;
    for (int i = 0; i < 8; i++)
        b[i] = -(float)i - 1;
    pn_ace_wave_splice(a, 2, 5, b, 4, 1, 3);  /* planar: channel 1 starts at a[5] / b[4] */
    CHECK(a[0] == -1.0f && a[1] == 11.0f && a[2] == 12.0f && a[3] == -4.0f && a[4] == 14.0f && a[5] == -5.0f &&
          a[8] == -8.0f && a[9] == 19.0f, "wave splice");
    float src[2 * 100], *p = NULL;
    for (int i = 0; i < 200; i++)
        src[i] = 1.0f + (float)i;
    size_t n = 0;
    int t0 = -1, t1 = -1;
    CHECK(pn_ace_outpaint(src, 2, 100, 100, 10, -0.5, 1.2, &p, &n, &t0, &t1) == 0 && n == 170 && t0 == 0 && t1 == 17 &&
          p[0] == 0.0f && p[49] == 0.0f && p[50] == 1.0f && p[149] == 100.0f && p[150] == 0.0f && p[169] == 0.0f &&
          p[170 + 50] == 101.0f, "extend both ways: n %zu region %d..%d", n, t0, t1);
    free(p), p = NULL;
    CHECK(pn_ace_outpaint(src, 2, 100, 100, 10, 0.3, -1, &p, &n, &t0, &t1) == 0 && n == 100 && t0 == 3 && t1 == 10,
          "inpaint to the end: region %d..%d", t0, t1);
    free(p), p = NULL;
    CHECK(pn_ace_outpaint(src, 2, 100, 100, 10, -0.4, -1, &p, &n, &t0, &t1) == 0 && n == 140 && t0 == 0 && t1 == 4,
          "prepend: region %d..%d", t0, t1);
    free(p), p = NULL;
    CHECK(pn_ace_outpaint(src, 2, 100, 100, 10, 0.5, 0.5, &p, &n, &t0, &t1) == -1 && p == NULL, "an empty region");
}

static void test_lookup(const char *dir)
{
    char path[256];
    snprintf(path, sizeof(path), "%s/te.gguf", dir);
    add(&TE, "token_embd.weight", VOC, TD, 0, 0, 1.0f);
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen3");
    CHECK(ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, TE.t, 1, 32) == 0, "write te");
    ft_gguf_kv_free(&kv);
    pn_gguf_file *f = pn_gguf_open(path);
    const int ids[3] = { 3, 0, 9 }, bad[2] = { 1, VOC };
    float out[3 * TD];
    CHECK(f && pn_ace_cond_lyric_lookup(f, ids, 3, TD, out) == 0, "lookup");
    int same = 1;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < TD; j++)
            same &= out[i * TD + j] == (float)TE.val[0][ids[i] * TD + j];
    CHECK(same, "lookup rows differ from the table");
    CHECK(f && pn_ace_cond_lyric_lookup(f, bad, 2, TD, out) == -1, "out-of-range id accepted");
    CHECK(f && pn_ace_cond_lyric_lookup(f, ids, 3, TD + 1, out) == -1, "wrong width accepted");
    if (f)
        pn_gguf_close(f);
}

int main(void)
{
    const char *dir = "build/test_acestep_cond";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    add_encoder("encoder.lyric_encoder", TD);
    add_encoder("encoder.timbre_encoder", TB);
    add(&M, "encoder.text_projector.weight", H, TD, 0, 0, 0.3f);
    add(&M, "silence_latent", SF, TB, 1, 0, 1.0f);
    add_encoder("detokenizer", H);
    add(&M, "tokenizer.quantizer.project_out.weight", H, 6, 0, 0, 0.3f);
    add(&M, "tokenizer.quantizer.project_out.bias", H, 0, 0, 0, 0.1f);
    add(&M, "detokenizer.proj_out.weight", TB, H, 0, 0, 0.3f);
    add(&M, "detokenizer.proj_out.bias", TB, 0, 0, 0, 0.1f);
    add(&M, "detokenizer.special_tokens", POOL, H, 0, 0, 0.5f);
    add_encoder("tokenizer.attention_pooler", H);  /* after the rest: their values do not move */
    add(&M, "tokenizer.audio_acoustic_proj.weight", H, TB, 0, 0, 0.3f);
    add(&M, "tokenizer.audio_acoustic_proj.bias", H, 0, 0, 0, 0.1f);
    add(&M, "tokenizer.attention_pooler.special_token", 1, H, 0, 0, 0.5f);
    add(&M, "tokenizer.quantizer.project_in.weight", 6, H, 0, 0, 0.3f);
    add(&M, "tokenizer.quantizer.project_in.bias", 6, 0, 0, 0, 0.1f);
    char path[256];
    snprintf(path, sizeof(path), "%s/tiny.gguf", dir);
    CHECK(write_model(path, "acestep-dit") == 0, "write");
    pn_gguf_file *f = pn_gguf_open(path);
    pn_ace_cond c;
    CHECK(f && pn_ace_cond_load(&c, f, pn_dit_ops_cpu(1)) == 0, "load");
    if (failures) {
        printf("test_acestep_cond: the tiny model does not load\n");
        return 1;
    }
    test_encode(&c);
    test_detok(&c);
    test_tokenize(&c);
    test_mode_context(&c);
    test_splices();
    pn_ace_cond_free(&c);
    pn_gguf_close(f);
    test_lookup(dir);
    levels_last = 4;
    snprintf(path, sizeof(path), "%s/bad_levels.gguf", dir);
    CHECK(write_model(path, "acestep-dit") == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_cond_load(&c, f, pn_dit_ops_cpu(1)) == -1, "FSQ levels [8, 8, 8, 5, 5, 4] accepted");
    if (f)
        pn_gguf_close(f);
    levels_last = 5;
    snprintf(path, sizeof(path), "%s/wrong_arch.gguf", dir);
    CHECK(write_model(path, "qwen3") == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_cond_load(&c, f, pn_dit_ops_cpu(1)) == -1, "wrong architecture accepted");
    if (f)
        pn_gguf_close(f);
    if (failures) {
        printf("test_acestep_cond: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_cond: all passed\n");
    return 0;
}
