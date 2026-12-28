/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_margins.c
 * @brief  Qwen3-TTS greedy margins per frame (G1a debugging): one line, greedy, non-streaming, penalty 1.0 (the
 *         reference's settings). Per frame from..to: the talker's pick, its top-2 margin over the codes + eos, where
 *         the raw argmax over every codec id lands (llama.cpp picks unmasked), and the smallest code predictor
 *         margin (which codebook). Totals: frames, and how many frames hold a margin under 1e-2 / 1e-1.
 *
 *           qwen3tts_margins <model.gguf> "<text>" [max_frames] [from] [to]
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/core/load_guard.h"
#include "../src/models/qwen3tts_model.h"
#include "../src/models/qwen3tts_talker.h"

typedef struct {
    int from, to, eos, codes, frame;
    double cp_min;
    int cp_k, n_lt2, n_lt1, raw_special;
} margins_t;

static void top2(const float *v, int n, int extra, int *best, double *margin)
{
    int b = -1, s = -1;
    for (int i = 0; i <= n; i++) {
        int id = i < n ? i : extra;
        if (id < 0)
            continue;
        if (b < 0 || v[id] > v[b]) {
            s = b;
            b = id;
        } else if (s < 0 || v[id] > v[s]) {
            s = id;
        }
    }
    *best = b;
    *margin = s >= 0 ? (double)v[b] - v[s] : 1e9;
}

static void on_step(void *user, int frame, int k, const float *logits, int n, int picked)
{
    margins_t *t = user;
    int best, raw = 0;
    double mg;
    if (k == 0) {
        top2(logits, t->codes, t->eos, &best, &mg);
        for (int i = 0; i < n; i++)
            raw = logits[i] > logits[raw] ? i : raw;
        t->raw_special += raw >= t->codes && raw != t->eos;
        t->cp_min = mg;
        t->cp_k = 0;
        t->frame = frame;
        if (frame >= t->from && frame <= t->to)
            printf("%4d talker pick %4d margin %8.4f raw argmax %4d%s", frame, picked, mg, raw,
                   raw >= t->codes && raw != t->eos ? " (SPECIAL)" : "");
        if (picked == t->eos) {
            if (frame >= t->from && frame <= t->to)
                printf("  eos\n");
        }
        return;
    }
    top2(logits, n, -1, &best, &mg);
    if (mg < t->cp_min) {
        t->cp_min = mg;
        t->cp_k = k;
    }
    if (k == 15) {
        t->n_lt2 += t->cp_min < 1e-2;
        t->n_lt1 += t->cp_min < 1e-1;
        if (frame >= t->from && frame <= t->to)
            printf("  min margin %8.4f at codebook %2d\n", t->cp_min, t->cp_k);
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: qwen3tts_margins <model.gguf> \"<text>\" [max_frames] [from] [to]\n");
        return 2;
    }
    pn_model *m = pn_load(argv[1]);
    if (!m || !m->tts) {
        fprintf(stderr, "not a Qwen3-TTS model: %s\n", pn_load_refusal_last());
        return 1;
    }
    const pn_q3tts_model *tm = m->tts;
    margins_t t = { argc > 4 ? atoi(argv[4]) : 0, argc > 5 ? atoi(argv[5]) : 1 << 30, tm->codec_eos, tm->cp.vocab,
                    0, 0.0, 0, 0, 0, 0 };
    pn_q3tts_gen_opts o = { .text = argv[2], .lang = "english", .greedy = 1, .non_streaming = 1,
                            .repetition_penalty = 1.0f, .max_frames = argc > 3 ? atoi(argv[3]) : 512,
                            .on_step = on_step, .step_user = &t };
    int *codes = NULL, frames = 0;
    char err[256];
    int rc = pn_q3tts_generate(m, &o, &codes, &frames, err, sizeof(err));
    if (rc != 0)
        fprintf(stderr, "generate failed: %s\n", err);
    else
        printf("frames %d; frames with a margin < 1e-2: %d, < 1e-1: %d; raw argmax on a special id: %d steps\n",
               frames, t.n_lt2, t.n_lt1, t.raw_special);
    free(codes);
    pn_model_free(m);
    return rc ? 1 : 0;
}
