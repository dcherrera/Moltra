/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_ref_check.c
 * @brief  Qwen3-TTS G1a tool: generate each line of a text file the way the llama.cpp reference job does (greedy,
 *         non-streaming prompt, repetition penalty 1.0, English, no speaker row), decode in the reference's chunks,
 *         write <out>/NNN.wav, and when a reference dir is given compare with its NNN.wav (length in frames,
 *         SNR, max |d|; the first differing sample shows where greedy codes split).
 *
 *           qwen3tts_ref_check <model.gguf> <lines.txt> <out_dir> [ref_dir] [max_frames]
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/audio/audio_encode.h"
#include "../src/audio/wav.h"
#include "../src/core/engine.h"
#include "../src/core/load_guard.h"
#include "../src/models/qwen3tts_model.h"
#include "../src/models/qwen3tts_talker.h"

static void *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
    long len = f && fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (len >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)len + 1)) != NULL &&
        fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        buf = NULL;
    }
    if (f)
        fclose(f);
    *n = buf ? (size_t)len : 0;
    return buf;
}

static int write_wav(const char *path, const float *pcm, size_t n)
{
    pn_bytes b = { 0 };
    int rc = pn_audio_encode(pcm, n, 1, 24000, PN_AUDIO_WAV, NULL, &b);
    FILE *f = rc == 0 ? fopen(path, "wb") : NULL;
    rc = f && fwrite(b.data, 1, b.len, f) == b.len ? 0 : -1;
    if (f)
        fclose(f);
    pn_bytes_free(&b);
    return rc;
}

static void compare(const char *ref_path, const float *ours, size_t n, int up)
{
    size_t rn = 0, m = 0;
    void *bytes = slurp(ref_path, &rn);
    float *ref = NULL;
    int rate = 0;
    if (!bytes || pn_wav_decode(bytes, rn, &ref, &m, &rate) != 0) {
        printf("  ref %s: unreadable\n", ref_path);
        free(bytes);
        return;
    }
    size_t k = m < n ? m : n, first = k;
    double sig = 0.0, err = 0.0, worst = 0.0;
    for (size_t i = 0; i < k; i++) {
        double d = (double)ours[i] - ref[i];
        sig += (double)ref[i] * ref[i];
        err += d * d;
        worst = fabs(d) > worst ? fabs(d) : worst;
        if (first == k && fabs(d) > 1e-3)
            first = i;
    }
    printf("  ref %zu samples (%zu frames), ours %zu (%zu frames): %s; SNR %.1f dB, max |d| %.4g, first |d| > 1e-3 at "
           "frame %zu\n",
           m, m / (size_t)up, n, n / (size_t)up, m == n ? "same length" : "LENGTH DIFFERS",
           err > 0 ? 10.0 * log10(sig / err) : 999.0, worst, first / (size_t)up);
    free(ref);
    free(bytes);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: qwen3tts_ref_check <model.gguf> <lines.txt> <out_dir> [ref_dir] [max_frames]\n");
        return 2;
    }
    const char *ref_dir = argc > 4 && strcmp(argv[4], "-") != 0 ? argv[4] : NULL;
    int max_frames = argc > 5 ? atoi(argv[5]) : 0;
    mkdir(argv[3], 0755);
    pn_model *m = pn_load(argv[1]);
    if (!m || !m->tts) {
        fprintf(stderr, "not a Qwen3-TTS model: %s\n", pn_load_refusal_last());
        return 1;
    }
    pn_q3tts_model *tm = m->tts;
    const int up = pn_q3tts_codec_upsample(&tm->codec);
    FILE *lf = fopen(argv[2], "r");
    char line[2048], err[256];
    int n = 0, bad = 0;
    while (lf && fgets(line, sizeof(line), lf)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0])
            continue;
        n++;
        pn_q3tts_gen_opts o = { .text = line, .lang = "english", .greedy = 1, .non_streaming = 1,
                                .repetition_penalty = 1.0f, .max_frames = max_frames };
        int *codes = NULL, frames = 0;
        if (pn_q3tts_generate(m, &o, &codes, &frames, err, sizeof(err)) != 0) {
            printf("%03d: generate failed: %s\n", n, err);
            bad++;
            continue;
        }
        float *pcm = calloc((size_t)frames * up + 1, sizeof(float));
        char path[1024];
        snprintf(path, sizeof(path), "%s/%03d.wav", argv[3], n);
        if (!pcm || pn_q3tts_codec_decode_chunked(tm->ops, &tm->codec, codes, frames, Q3C_CHUNK, Q3C_LEFT_CONTEXT,
                                                  pcm) != 0 || write_wav(path, pcm, (size_t)frames * up) != 0) {
            printf("%03d: decode / write failed\n", n);
            bad++;
        } else {
            printf("%03d: %d frames (%.2f s): %s\n", n, frames, frames / 12.5, line);
            if (ref_dir) {
                snprintf(path, sizeof(path), "%s/%03d.wav", ref_dir, n);
                compare(path, pcm, (size_t)frames * up, up);
            }
        }
        free(pcm);
        free(codes);
    }
    if (lf)
        fclose(lf);
    pn_model_free(m);
    printf("%d lines, %d failed\n", n, bad);
    return bad ? 1 : 0;
}
