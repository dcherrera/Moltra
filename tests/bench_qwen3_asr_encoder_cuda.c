/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * bench_qwen3_asr_encoder_cuda.c — the Qwen3-ASR encoder (pn_asr_encode with the CUDA op table) on
 * ONE die at the model's full shapes: 24 layers, d 1024, 16 heads, FFN 4096, out 2048, BF16 weights
 * (random; speed does not depend on the values). Times one encode per clip length after a warm-up and
 * prints, per length:
 *   encode <s> s: <ms> ms, <ms per audio s> ms/audio s, <tokens> tokens
 *   @assay metric step=<s> ms_per_audio_s=<v> ms=<v>
 *   @assay done status=ok (or status=fail when an encode fails)
 * The GEMM arm comes from PN_ASR_CUDA_GEMM (default: f32 weights through cuBLAS SGEMM; nx: the
 * weight type's batched matvec). After each timed encode an untimed one counts driver calls (fc_call_census):
 *   census: <n> launches (<per audio s>), <syncs>, <h2d>, <d2h>
 *
 * Usage: bench_qwen3_asr_encoder_cuda [seconds ...]   (default 10 30 120)
 * NOT part of the suite (needs a CUDA die). Exit 0 when every encode ran.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cuda/fc_cuda.h"
#include "../src/models/qwen3_asr.h"
#include "../src/models/qwen3_asr_ops_cuda.h"

#ifdef USE_CUDA

static float frand(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return ((float)((*s >> 8) & 0xffff) / 65535.0f - 0.5f);
}

/* A host BF16 matrix [r][c] of small random values (owned by the bench, never freed). */
static pn_asr_weight bf16_w(int r, int c, unsigned *s, float scale)
{
    uint16_t *v = malloc((size_t)r * c * sizeof(uint16_t));
    for (size_t i = 0; v && i < (size_t)r * c; i++) {
        float f = frand(s) * scale;
        uint32_t bits;
        memcpy(&bits, &f, sizeof bits);
        v[i] = (uint16_t)(bits >> 16);
    }
    pn_asr_weight w = { v, NULL, PN_ASR_W_BF16, r, c };
    return w;
}

/* A device vector of n values around base. */
static pn_asr_buf dev_vec(const pn_asr_ops *o, int n, float base, unsigned *s)
{
    pn_asr_buf b = { 0 };
    float *h = malloc((size_t)n * sizeof(float));
    for (int i = 0; h && i < n; i++)
        h[i] = base + frand(s) * 0.1f;
    if (h && o->alloc(o->ctx, &b, (size_t)n) == 0)
        o->upload(o->ctx, &b, h, (size_t)n);
    free(h);
    return b;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    char err[256];
    pn_asr_ops *o = pn_asr_ops_cuda_new(0, err, sizeof err);
    if (!o) {
        fprintf(stderr, "bench: %s\n", err);
        return 1;
    }
    pn_asr_hparams hp = { 0 };
    hp.sample_rate = 16000; hp.n_fft = 400; hp.hop = 160; hp.n_mels = 128;
    hp.chunk_frames = 100; hp.window_frames = 800; hp.conv_ch = 480;
    hp.d_model = 1024; hp.n_layer = 24; hp.n_head = 16; hp.ffn = 4096; hp.out_dim = 2048;
    hp.max_source_positions = 1500; hp.ln_eps = 1e-5f;

    static pn_asr_encoder_weights w;
    unsigned s = 7;
    w.conv[0] = bf16_w(480, 9, &s, 0.3f);
    w.conv[1] = bf16_w(480, 4320, &s, 0.02f);
    w.conv[2] = bf16_w(480, 4320, &s, 0.02f);
    for (int i = 0; i < 3; i++)
        w.conv_b[i] = dev_vec(o, 480, 0.0f, &s);
    w.conv_out = bf16_w(1024, 7680, &s, 0.01f);
    int rc = 0;
    for (int l = 0; l < hp.n_layer; l++) {
        pn_asr_enc_layer *L = &w.layer[l];
        L->ln1_g = dev_vec(o, 1024, 1.0f, &s); L->ln1_b = dev_vec(o, 1024, 0.0f, &s);
        L->ln2_g = dev_vec(o, 1024, 1.0f, &s); L->ln2_b = dev_vec(o, 1024, 0.0f, &s);
        L->wq = bf16_w(1024, 1024, &s, 0.03f); L->wk = bf16_w(1024, 1024, &s, 0.03f);
        L->wv = bf16_w(1024, 1024, &s, 0.03f); L->wo = bf16_w(1024, 1024, &s, 0.03f);
        L->w1 = bf16_w(4096, 1024, &s, 0.03f); L->w2 = bf16_w(1024, 4096, &s, 0.015f);
        L->bq = dev_vec(o, 1024, 0.0f, &s); L->bk = dev_vec(o, 1024, 0.0f, &s);
        L->bv = dev_vec(o, 1024, 0.0f, &s); L->bo = dev_vec(o, 1024, 0.0f, &s);
        L->b1 = dev_vec(o, 4096, 0.0f, &s); L->b2 = dev_vec(o, 1024, 0.0f, &s);
        pn_asr_weight *m[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w2 };
        for (int i = 0; i < 6; i++)
            rc |= o->upload_weight(o->ctx, m[i]);
    }
    w.ln_post_g = dev_vec(o, 1024, 1.0f, &s); w.ln_post_b = dev_vec(o, 1024, 0.0f, &s);
    w.proj1 = bf16_w(1024, 1024, &s, 0.03f); w.proj2 = bf16_w(2048, 1024, &s, 0.03f);
    w.proj1_b = dev_vec(o, 1024, 0.0f, &s); w.proj2_b = dev_vec(o, 2048, 0.0f, &s);
    rc |= o->upload_weight(o->ctx, &w.proj1) | o->upload_weight(o->ctx, &w.proj2);
    if (rc) {
        fprintf(stderr, "bench: weight upload failed\n");
        return 1;
    }
    const char *gemm = getenv("PN_ASR_CUDA_GEMM");
    printf("bench_qwen3_asr_encoder_cuda: gemm %s, 24 layers, bf16 weights\n", gemm ? gemm : "sgemm");

    int lens[16] = { 10, 30, 120 }, n_len = 3;
    if (argc > 1) {
        n_len = 0;
        for (int i = 1; i < argc && n_len < 16; i++)
            lens[n_len++] = atoi(argv[i]);
    }
    for (int k = -1; k < n_len; k++) {   /* k = -1: warm-up on 1 s */
        int sec = k < 0 ? 1 : lens[k];
        int frames = sec * 100;
        float *mel = malloc((size_t)hp.n_mels * frames * sizeof(float));
        float *out = malloc((size_t)(pn_asr_encoder_tokens(frames) + 16) * hp.out_dim * sizeof(float));
        for (size_t i = 0; mel && i < (size_t)hp.n_mels * frames; i++)
            mel[i] = frand(&s);
        int n_tok = 0;
        double t0 = now_ms();
        int erc = mel && out ? pn_asr_encode(o, &hp, &w, mel, frames, out, &n_tok) : -1;
        double ms = now_ms() - t0;
        /* Census: one more encode, untimed, counting driver calls (fc_call_census). */
        fc_call_census c0, c1;
        if (erc == 0 && k >= 0) {
            fc_call_census_enable(1);
            fc_call_census_read(&c0);
            erc = pn_asr_encode(o, &hp, &w, mel, frames, out, &n_tok);
            fc_call_census_read(&c1);
            fc_call_census_enable(0);
        }
        free(mel);
        free(out);
        if (erc != 0) {
            fprintf(stderr, "bench: encode of %d s failed\n", sec);
            printf("@assay done status=fail reason=encode\n");
            return 1;
        }
        if (k < 0)
            continue;
        unsigned long long launches = c1.launches - c0.launches;
        printf("encode %d s: %.1f ms, %.2f ms/audio s, %d tokens\n", sec, ms, ms / sec, n_tok);
        printf("  census: %llu launches (%.1f per audio s), %llu syncs, %llu h2d, %llu d2h\n", launches,
               (double)launches / sec, c1.syncs - c0.syncs, (c1.h2d_sync + c1.h2d_async) - (c0.h2d_sync + c0.h2d_async),
               (c1.d2h_sync + c1.d2h_async) - (c0.d2h_sync + c0.d2h_async));
        printf("@assay metric step=%d ms_per_audio_s=%.3f ms=%.1f launches_per_audio_s=%.1f\n", sec, ms / sec, ms,
               (double)launches / sec);
    }
    printf("@assay done status=ok\n");
    pn_asr_ops_cuda_free(o);
    return 0;
}

#else

int main(void)
{
    fprintf(stderr, "bench_qwen3_asr_encoder_cuda: build with USE_CUDA=1\n");
    return 1;
}

#endif /* USE_CUDA */
