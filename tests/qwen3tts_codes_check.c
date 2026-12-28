/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_codes_check.c
 * @brief  Qwen3-TTS G1a against the reference dump (Foundry tools/tts/qwen3tts_refdump: NNN.codes, NNN.logits,
 *         NNN.steps), per line, on the reference's settings (greedy, non-streaming, penalty 1.0, English):
 *           codec   the reference codes through our codec vs the reference WAV (wav_dir/NNN.wav): SNR, max |d|
 *           free    our greedy codes vs the reference's: first differing frame / codebook, and the reference's
 *                   top-2 margin at that frame's talker step (the spec's rule: identical up to a margin < 1e-4)
 *           forced  the reference codes fed in (teacher forcing): talker argmax agreement (unmasked, as llama.cpp
 *                   picks), code predictor agreement, all 16 codebooks together, max |logit d| over the codec ids
 *
 *           qwen3tts_codes_check <model.gguf> <lines.txt> <dump_dir> [wav_dir]
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/audio/wav.h"
#include "../src/core/engine.h"
#include "../src/core/load_guard.h"
#include "../src/models/qwen3tts_model.h"
#include "../src/models/qwen3tts_talker.h"

#define CB 16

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

typedef struct {
    const int *ref;      /* [frames][16] */
    const float *rlog;   /* [steps][n] */
    int frames, steps, n;
    long agree_c0, agree_cp, agree_all, total_cp;
    double max_d;
    int first_c0_miss, frame_ok;
} forced_t;

static void on_step(void *user, int step, int k, const float *logits, int n, int picked)
{
    forced_t *t = user;
    if (k > 0) {   /* the code predictor: the reference gives its picks, not its logits */
        if (step < t->frames) {
            const int want = t->ref[(size_t)step * CB + k], ok = picked == want;
            if (!ok)   /* how close was it: our logit of our pick over our logit of the reference's code */
                printf("  forced: code predictor miss frame %d codebook %d: ours %d, ref %d, our gap %.4f\n", step, k,
                       picked, want, (double)logits[picked] - logits[want]);
            t->agree_cp += ok;
            t->total_cp++;
            t->frame_ok &= ok;
            t->agree_all += k == CB - 1 && t->frame_ok;
        }
        return;
    }
    if (n != t->n || step >= t->steps)
        return;
    int best = 0, rbest = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)logits[i] - t->rlog[(size_t)step * n + i]);
        t->max_d = d > t->max_d ? d : t->max_d;
        best = logits[i] > logits[best] ? i : best;
        rbest = t->rlog[(size_t)step * n + i] > t->rlog[(size_t)step * n + rbest] ? i : rbest;
    }
    t->agree_c0 += best == rbest;
    if (best != rbest && t->first_c0_miss < 0)
        t->first_c0_miss = step;
    t->frame_ok = best == rbest;
}

static double ref_margin(const char *steps_path, int step)
{
    FILE *f = fopen(steps_path, "r");
    int s, id;
    double mg, out = -1.0;   /* -1: no such step (-ffast-math: no NaN) */
    while (f && fscanf(f, "%d %d %lf", &s, &id, &mg) == 3)
        if (s == step) {
            out = mg;
            break;
        }
    if (f)
        fclose(f);
    return out;
}

static void codec_check(pn_q3tts_model *tm, const int *codes, int frames, const char *wav)
{
    const int up = pn_q3tts_codec_upsample(&tm->codec);
    size_t nb = 0, m = 0;
    void *bytes = slurp(wav, &nb);
    float *ref = NULL, *pcm = calloc((size_t)frames * up + 1, sizeof(float));
    int rate = 0;
    if (!bytes || !pcm || pn_wav_decode(bytes, nb, &ref, &m, &rate) != 0 ||
        pn_q3tts_codec_decode_chunked(tm->ops, &tm->codec, codes, frames, Q3C_CHUNK, Q3C_LEFT_CONTEXT, pcm) != 0) {
        printf("  codec: %s unreadable or decode failed\n", wav);
    } else {
        size_t k = m < (size_t)frames * up ? m : (size_t)frames * up;
        double sig = 0, err = 0, worst = 0;
        for (size_t i = 0; i < k; i++) {   /* the reference WAV is 16-bit: ~3e-5 of rounding */
            double d = (double)pcm[i] - ref[i];
            sig += (double)ref[i] * ref[i];
            err += d * d;
            worst = fabs(d) > worst ? fabs(d) : worst;
        }
        printf("  codec: ref codes through ours vs the reference WAV: %zu / %zu samples, SNR %.1f dB, max |d| %.3g\n",
               (size_t)frames * up, m, err > 0 ? 10 * log10(sig / err) : 999.0, worst);
    }
    free(ref);
    free(pcm);
    free(bytes);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: qwen3tts_codes_check <model.gguf> <lines.txt> <dump_dir> [wav_dir]\n");
        return 2;
    }
    pn_model *m = pn_load(argv[1]);
    if (!m || !m->tts) {
        fprintf(stderr, "not a Qwen3-TTS model: %s\n", pn_load_refusal_last());
        return 1;
    }
    pn_q3tts_model *tm = m->tts;
    FILE *lf = fopen(argv[2], "r");
    char line[2048], path[1024], err[256];
    int n = 0, bad = 0;
    long sum_c0 = 0, sum_all = 0, sum_cp = 0, sum_tcp = 0, sum_steps = 0, sum_frames = 0;
    double sum_max_d = 0;
    while (lf && fgets(line, sizeof(line), lf)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0])
            continue;
        n++;
        size_t nc = 0, nl = 0;
        snprintf(path, sizeof(path), "%s/%03d.codes", argv[3], n);
        int *ref = slurp(path, &nc);
        snprintf(path, sizeof(path), "%s/%03d.logits", argv[3], n);
        float *rlog = slurp(path, &nl);
        const int frames = (int)(nc / (sizeof(int) * CB)), steps = (int)(nl / (sizeof(float) * tm->codec_vocab));
        if (!ref || !rlog || frames < 1) {
            printf("%03d: no reference dump\n", n);
            free(ref);
            free(rlog);
            continue;
        }
        printf("%03d: reference %d frames, %d steps: %s\n", n, frames, steps, line);
        if (argc > 4) {
            snprintf(path, sizeof(path), "%s/%03d.wav", argv[4], n);
            codec_check(tm, ref, frames, path);
        }
        /* free greedy run, capped one past the reference */
        int *ours = NULL, fo = 0;
        pn_q3tts_gen_opts o = { .text = line, .lang = "english", .greedy = 1, .non_streaming = 1,
                                .repetition_penalty = 1.0f, .max_frames = frames + 1 };
        if (pn_q3tts_generate(m, &o, &ours, &fo, err, sizeof(err)) != 0) {
            printf("  free: generate failed: %s\n", err);
            bad++;
        } else {
            int ff = -1, fk = -1;
            for (int f = 0; f < fo && f < frames && ff < 0; f++)
                for (int k = 0; k < CB; k++)
                    if (ours[(size_t)f * CB + k] != ref[(size_t)f * CB + k]) {
                        ff = f;
                        fk = k;
                        break;
                    }
            snprintf(path, sizeof(path), "%s/%03d.steps", argv[3], n);
            if (ff < 0 && fo == frames)
                printf("  free: greedy codes IDENTICAL (%d frames, both stop)\n", fo);
            else if (ff < 0)
                printf("  free: identical through frame %d; ours %d frames, ref %d (stop step margin %.3g)\n",
                       (fo < frames ? fo : frames) - 1, fo, frames, ref_margin(path, fo < frames ? fo : frames));
            else
                printf("  free: first difference frame %d codebook %d (ref talker margin there %.3g)\n", ff, fk,
                       ref_margin(path, ff));
        }
        free(ours);
        /* teacher forced on the reference codes */
        forced_t t = { ref, rlog, frames, steps, tm->codec_vocab, 0, 0, 0, 0, 0.0, -1, 0 };
        pn_q3tts_gen_opts fo2 = { .text = line, .lang = "english", .greedy = 1, .non_streaming = 1,
                                  .repetition_penalty = 1.0f, .max_frames = frames + 1, .force_codes = ref,
                                  .n_force_frames = frames, .on_step = on_step, .step_user = &t };
        int *fc = NULL, ffc = 0;
        if (pn_q3tts_generate(m, &fo2, &fc, &ffc, err, sizeof(err)) != 0) {
            printf("  forced: generate failed: %s\n", err);
            bad++;
        } else {
            const int st = steps < frames + 1 ? steps : frames + 1;
            printf("  forced: talker argmax %ld / %d (first miss step %d), code predictor %ld / %ld, all 16 %ld / %d, "
                   "max |logit d| %.3g\n",
                   t.agree_c0, st, t.first_c0_miss, t.agree_cp, t.total_cp, t.agree_all, frames, t.max_d);
            sum_c0 += t.agree_c0;
            sum_steps += st;
            sum_cp += t.agree_cp;
            sum_tcp += t.total_cp;
            sum_all += t.agree_all;
            sum_frames += frames;
            sum_max_d = t.max_d > sum_max_d ? t.max_d : sum_max_d;
        }
        free(fc);
        free(ref);
        free(rlog);
    }
    if (lf)
        fclose(lf);
    if (sum_steps)
        printf("forced total: talker %.3f%%, code predictor %.3f%%, all 16 %.3f%% of frames, max |logit d| %.3g\n",
               100.0 * sum_c0 / sum_steps, sum_tcp ? 100.0 * sum_cp / sum_tcp : 0.0, 100.0 * sum_all / sum_frames,
               sum_max_d);
    pn_model_free(m);
    return bad ? 1 : 0;
}
