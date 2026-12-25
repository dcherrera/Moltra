/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3tts_codec.c
 * @brief  The Qwen3-TTS codec decoder on a tiny random codec: output length and range, causality (codes from frame
 *         f on never change a sample before f * upsample: the causal pads and transposed-conv trims), one chunk
 *         equals the plain decode, a bad code is refused, the output clamp holds at +-1.
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/models/qwen3tts_codec.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

static const pn_voc_ops *OPS;
static uint64_t SEED = 7;

static pn_vbuf rnd(size_t n, float scale)
{
    pn_vbuf b;
    OPS->alloc(&b, n);
    for (size_t i = 0; i < n; i++)
        b.ptr[i] = scale * check_rand_f(&SEED);
    return b;
}

static q3c_lin lin(size_t w, size_t b, float scale)
{
    q3c_lin l = { rnd(w, scale), { 0 } };
    if (b)
        l.b = rnd(b, 0.1f);
    return l;
}

static q3c_snake sn(int c)
{
    return (q3c_snake){ rnd((size_t)c, 0.5f), rnd((size_t)c, 0.5f) };
}

/* Distinct sizes so a mixed-up dimension shows: codebook 8 x 4 (vq 4 -> 6), hidden 8, latent 10, q/k/v 2 heads x 6,
 * 2 layers, ffn 16, window 3, decoder 16, up ratios 2 2, rates 2 2 2 2. */
enum { VQ = 4, VO = 6, HID = 8, LAT = 10, QD = 12, FFN = 16 };

static void build(pn_q3tts_codec *c, q3c_layer *layers)
{
    memset(c, 0, sizeof(*c));
    *c = (pn_q3tts_codec){ .codebook_size = 8, .vq_dim = VQ, .vq_out = VO, .latent = LAT, .hidden = HID,
                           .heads = 2, .head_dim = QD / 2, .layers = 2, .ffn = FFN, .window = 3, .decoder_dim = 16,
                           .rates = { 2, 2, 2, 2 }, .up_ratios = { 2, 2 }, .rope_theta = 10000.0f, .rms_eps = 1e-5f };
    for (int q = 0; q < Q3C_CODEBOOKS; q++)
        c->codebook[q] = rnd(8 * VQ, 1.0f);
    c->group_proj[0] = rnd(VO * VQ, 0.5f);
    c->group_proj[1] = rnd(VO * VQ, 0.5f);
    c->pre_conv = lin(LAT * VO * 3, LAT, 0.3f);
    c->t_in = lin(HID * LAT, HID, 0.3f);
    c->t_out = lin(LAT * HID, LAT, 0.3f);
    for (int l = 0; l < 2; l++)
        layers[l] = (q3c_layer){ rnd(HID, 1.0f), rnd(QD * HID, 0.3f), rnd(QD * HID, 0.3f), rnd(QD * HID, 0.3f),
                                 rnd(HID * QD, 0.3f), rnd(HID, 1.0f), rnd(FFN * HID, 0.3f), rnd(FFN * HID, 0.3f),
                                 rnd(HID * FFN, 0.3f) };
    c->layer = layers;
    c->t_norm = rnd(HID, 1.0f);
    for (int u = 0; u < Q3C_UPS; u++)
        c->stage[u] = (q3c_upstage){ lin(LAT * LAT * 2, LAT, 0.3f), lin(LAT * 7, LAT, 0.3f), rnd(LAT, 1.0f),
                                     rnd(LAT, 0.1f), lin(4 * LAT * LAT, 4 * LAT, 0.2f), lin(LAT * 4 * LAT, LAT, 0.2f) };
    c->dec_in = lin(16 * LAT * 7, 16, 0.2f);
    for (int i = 0, ch = 16; i < Q3C_BLOCKS; i++, ch /= 2) {
        q3c_block *B = &c->blk[i];
        int h = ch / 2;
        B->act = sn(ch);
        B->up = lin((size_t)ch * h * 4, (size_t)h, 0.3f);
        for (int r = 0; r < 3; r++)
            B->res[r] = (q3c_resunit){ sn(h), sn(h), lin((size_t)h * h * 7, (size_t)h, 0.3f),
                                       lin((size_t)h * h, (size_t)h, 0.3f) };
    }
    c->final_act = sn(1);
    c->dec_out = lin(7, 1, 0.5f);
}

int main(void)
{
    enum { T = 9, F = 5 };
    pn_q3tts_codec c;
    q3c_layer layers[2];
    int codes[T * Q3C_CODEBOOKS], other[T * Q3C_CODEBOOKS];

    OPS = pn_voc_ops_cpu();
    build(&c, layers);
    const int up = pn_q3tts_codec_upsample(&c), n = T * up;
    CHECK(up == 64, "upsample %d", up);
    for (int i = 0; i < T * Q3C_CODEBOOKS; i++)
        codes[i] = other[i] = (int)(check_rand_f(&SEED) * 4.0f + 4.0f) & 7;
    for (int i = F * Q3C_CODEBOOKS; i < T * Q3C_CODEBOOKS; i++)
        other[i] = (codes[i] + 3) & 7;
    float *a = calloc((size_t)n, sizeof(float)), *b = calloc((size_t)n, sizeof(float));
    float *ch = calloc((size_t)n, sizeof(float));

    CHECK(pn_q3tts_codec_decode(OPS, &c, codes, T, a) == 0, "decode");
    double peak = 0.0;
    int finite = 1;
    for (int i = 0; i < n; i++) {
        finite &= !check_is_nan(a[i]);
        if (fabs(a[i]) > peak)
            peak = fabs(a[i]);
    }
    CHECK(finite && peak > 0.0 && peak <= 1.0, "finite, nonzero, within +-1 (peak %.3g)", peak);
    CHECK(pn_q3tts_codec_decode(OPS, &c, other, T, b) == 0, "decode, codes changed from frame %d", F);
    int first_diff = -1;
    for (int i = 0; i < n && first_diff < 0; i++)
        if (a[i] != b[i])
            first_diff = i;
    CHECK(first_diff >= F * up, "causal: first changed sample %d, frame %d starts at %d", first_diff, F, F * up);
    CHECK(first_diff >= 0, "the changed frames change the output");
    CHECK(pn_q3tts_codec_decode_chunked(OPS, &c, codes, T, T, 2, ch) == 0 && memcmp(ch, a, sizeof(float) * n) == 0,
          "one chunk equals the plain decode");
    CHECK(pn_q3tts_codec_decode_chunked(OPS, &c, codes, T, 4, 2, ch) == 0, "chunks of 4 with 2 frames of context");
    float worst = 0.0f;
    for (int i = 0; i < 4 * up; i++)   /* chunk 1 has no context: causal, so it is the full decode's start */
        worst = fmaxf(worst, fabsf(ch[i] - a[i]));
    CHECK(worst < 1e-5f, "first chunk = the full decode's first 4 frames (max |d| %.3g)", worst);
    float *win = calloc((size_t)6 * up, sizeof(float));   /* chunk 2 = frames 2..7 decoded, the first 2 cut */
    CHECK(pn_q3tts_codec_decode(OPS, &c, codes + 2 * Q3C_CODEBOOKS, 6, win) == 0 &&
              memcmp(ch + 4 * up, win + 2 * up, sizeof(float) * 4 * up) == 0,
          "second chunk = its context window decoded, context samples dropped");
    free(win);
    codes[3] = 8;
    CHECK(pn_q3tts_codec_decode(OPS, &c, codes, T, a) != 0, "code out of range refused");
    codes[3] = 1;
    c.dec_out.b.ptr[0] = 5.0f;
    CHECK(pn_q3tts_codec_decode(OPS, &c, codes, T, a) == 0 && a[0] == 1.0f && a[n - 1] == 1.0f, "clamp at +1");
    free(a);
    free(b);
    free(ch);
    return check_report("test_qwen3tts_codec");
}
