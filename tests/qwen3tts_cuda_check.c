/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_cuda_check.c
 * @brief  Qwen3-TTS K80 gate (talker + code predictor on one die) against the CPU oracle, greedy, the model's own
 *         prompt (streaming text, English), repetition penalty 1.0 (so the argmax of the raw logits is the pick):
 *
 *           qwen3tts_cuda_check <model.gguf> <lines.txt> --dump <dir> [max_frames]   CPU oracle (pn_load_ex cpu_only)
 *           qwen3tts_cuda_check <model.gguf> <lines.txt> --ref <dir> [max_frames]    the die vs that dump
 *
 *         --dump writes per line NNN.codes int32 [frames][16], NNN.logits f32 [frames + 1][3072] (talker, raw; the
 *         last row is the eos step), NNN.cplogits f32 [frames][15][2048], NNN.steps (frame k pick margin; talker
 *         margins over the ids our sampler can pick: codes 0-2047 and eos), NNN.pcm f32 24 kHz (the codes through
 *         the model's codec, chunked as the reference: the codec gate's oracle), NNN.xvec (the speaker encoder
 *         on that waveform). A line whose NNN.xvec (written last) is there at full size is kept: a dump resumes.
 *         --ref runs, per line: FREE, greedy on the die vs the dump's picks: identical, or identical up to the first
 *         step whose top-2 margin (either side) is < 1e-4 (a near tie: reported), else a failure; FORCED, the dump's
 *         codes fed in: argmax agreement of every step (talker over the pickable ids, code predictor over its
 *         vocab) and max |logit d|. Pass: every line free-OK and forced agreement >= 99.9 %. Prints ms per frame
 *         (talker / code predictor) and RTF; exits 0 on pass, 1 on fail.
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/core/load_guard.h"
#include "../src/models/qwen3tts_model.h"
#include "../src/models/qwen3tts_talker.h"

#define CB Q3T_CODEBOOKS
#define TIE 1e-4
#define MAX_STEPS 4096

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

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

static int spit(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    int rc = f && fwrite(data, 1, n, f) == n ? 0 : -1;
    if (f && fclose(f) != 0)
        rc = -1;
    return rc;
}

/* Argmax and top-2 margin; the talker (k = 0) looks only at the ids the sampler can pick. */
static int pick(const float *l, int n, int k, int eos, double *margin)
{
    int best = -1, second = -1;
    for (int i = 0; i < n; i++) {
        if (k == 0 && i >= 2048 && i != eos)
            continue;
        if (best < 0 || l[i] > l[best]) {
            second = best;
            best = i;
        } else if (second < 0 || l[i] > l[second]) {
            second = i;
        }
    }
    *margin = second < 0 ? 1e30 : (double)l[best] - l[second];
    return best;
}

/* One run's record: every step's logits (talker rows 3072, code predictor rows 2048) and timing. */
typedef struct {
    int eos, tv, cv, max_frames;
    float *tlog, *clog;          /* [MAX frames + 1][tv], [MAX frames][15][cv] */
    int steps;                   /* talker rows written */
    double t_last, t_talker, t_cp;
    /* forced compare against a dump */
    const int *ref;
    const float *rtlog, *rclog;
    int ref_frames, ref_steps;   /* ref_steps = ref_frames + 1 when the dump ended on eos, ref_frames at a cap */
    long agree, total;
    double max_d;
} rec_t;

static void on_step(void *user, int frame, int k, const float *logits, int n, int picked)
{
    rec_t *r = user;
    double t = now_s();
    (void)picked;
    if (k == 0)
        r->t_talker += t - r->t_last;
    else
        r->t_cp += t - r->t_last;
    r->t_last = t;
    if (frame > r->max_frames)
        return;
    if (k == 0 && n == r->tv) {
        memcpy(r->tlog + (size_t)frame * r->tv, logits, sizeof(float) * (size_t)n);
        r->steps = frame + 1;
    } else if (k > 0 && n == r->cv && frame < r->max_frames) {
        memcpy(r->clog + ((size_t)frame * (CB - 1) + (k - 1)) * r->cv, logits, sizeof(float) * (size_t)n);
    }
    if (!r->ref || (k == 0 && frame >= r->ref_steps) || (k > 0 && frame >= r->ref_frames))
        return;
    const float *ref = k == 0 ? r->rtlog + (size_t)frame * r->tv : r->rclog + ((size_t)frame * (CB - 1) + k - 1) * r->cv;
    double mg;
    int want = k == 0 && frame == r->ref_frames ? r->eos : r->ref[(size_t)frame * CB + k];
    r->agree += pick(logits, n, k, r->eos, &mg) == want;
    r->total++;
    for (int i = 0; i < n; i++) {
        if (logits[i] <= -1e29f || ref[i] <= -1e29f)   /* a masked id (the eos step): the pick above counts it */
            continue;
        double d = fabs((double)logits[i] - ref[i]);
        r->max_d = d > r->max_d ? d : r->max_d;
    }
}

static int rec_init(rec_t *r, const pn_q3tts_model *tm, int max_frames)
{
    memset(r, 0, sizeof(*r));
    r->eos = tm->codec_eos;
    r->tv = tm->codec_vocab;
    r->cv = tm->cp.vocab;
    r->max_frames = max_frames;
    r->tlog = malloc(sizeof(float) * (size_t)(max_frames + 1) * r->tv);
    r->clog = malloc(sizeof(float) * (size_t)max_frames * (CB - 1) * r->cv);
    return r->tlog && r->clog ? 0 : -1;
}

static int run(pn_model *m, const char *text, int max_frames, rec_t *r, const int *force, int n_force, int **codes,
               int *frames)
{
    char err[256];
    pn_q3tts_gen_opts o = { .text = text, .lang = "english", .greedy = 1, .repetition_penalty = 1.0f,
                            .max_frames = max_frames,
                            .force_codes = force, .n_force_frames = n_force, .on_step = on_step, .step_user = r };
    r->t_last = now_s();
    if (pn_q3tts_generate(m, &o, codes, frames, err, sizeof(err)) != 0) {
        printf("  generate failed: %s\n", err);
        return -1;
    }
    return 0;
}

static int dump_line(pn_model *m, const char *text, int max_frames, const char *dir, int n)
{
    rec_t r;
    int *codes = NULL, frames = 0, rc = -1;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%03d.xvec", dir, n);
    FILE *done = fopen(path, "rb");
    long have = done && fseek(done, 0, SEEK_END) == 0 ? ftell(done) : -1;
    if (done)
        fclose(done);
    if (have == (long)(sizeof(float) * (size_t)((const pn_q3tts_model *)m->tts)->spk.dim)) {
        printf("%03d: kept (dumped before)\n", n);
        return 0;
    }
    if (rec_init(&r, m->tts, max_frames) == 0 && run(m, text, max_frames, &r, NULL, 0, &codes, &frames) == 0) {
        snprintf(path, sizeof(path), "%s/%03d.codes", dir, n);
        rc = spit(path, codes, sizeof(int) * (size_t)frames * CB);
        snprintf(path, sizeof(path), "%s/%03d.logits", dir, n);
        rc |= spit(path, r.tlog, sizeof(float) * (size_t)r.steps * r.tv);
        snprintf(path, sizeof(path), "%s/%03d.cplogits", dir, n);
        rc |= spit(path, r.clog, sizeof(float) * (size_t)frames * (CB - 1) * r.cv);
        snprintf(path, sizeof(path), "%s/%03d.steps", dir, n);
        FILE *f = fopen(path, "w");
        for (int s = 0; f && s < r.steps; s++)
            for (int k = 0; k < (s < frames ? CB : 1); k++) {
                double mg;
                const float *l = k == 0 ? r.tlog + (size_t)s * r.tv : r.clog + ((size_t)s * (CB - 1) + k - 1) * r.cv;
                int p = pick(l, k == 0 ? r.tv : r.cv, k, r.eos, &mg);
                fprintf(f, "%d %d %d %.6g\n", s, k, p, mg);
            }
        rc |= f && fclose(f) == 0 ? 0 : -1;
        /* the codec (the model's op table) on the greedy codes: the oracle waveform for the codec gate */
        const pn_q3tts_model *tm = m->tts;
        const size_t ns = (size_t)frames * (size_t)pn_q3tts_codec_upsample(&tm->codec);
        float *pcm = frames > 0 ? calloc(ns, sizeof(float)) : NULL;
        double t0 = now_s();
        if (pcm && pn_q3tts_codec_decode_chunked(tm->ops, &tm->codec, codes, frames, Q3C_CHUNK, Q3C_LEFT_CONTEXT,
                                                  pcm) == 0) {
            snprintf(path, sizeof(path), "%s/%03d.pcm", dir, n);
            rc |= spit(path, pcm, sizeof(float) * ns);
            /* the speaker encoder on that waveform: the x-vector gate's oracle */
            size_t nf = pn_q3tts_spk_mel_frames(ns);
            float *mel = nf ? malloc(sizeof(float) * 128 * nf) : NULL, *xv = malloc(sizeof(float) * (size_t)tm->spk.dim);
            if (mel && xv && pn_q3tts_spk_mel(pcm, ns, mel) == 0 &&
                pn_q3tts_spk_embed(tm->ops, &tm->spk, mel, (int)nf, xv) == 0) {
                snprintf(path, sizeof(path), "%s/%03d.xvec", dir, n);
                rc |= spit(path, xv, sizeof(float) * (size_t)tm->spk.dim);
            }
            free(mel);
            free(xv);
            printf("%03d: codec %.2f s for %.2f s of audio\n", n, now_s() - t0, (double)ns / 24000.0);
        } else if (frames > 0) {
            printf("%03d: codec decode failed\n", n);
            rc = -1;
        }
        free(pcm);
        printf("%03d: %d frames (%s), talker %.1f ms/frame, code predictor %.1f ms/frame\n", n, frames,
               r.steps > frames ? "eos" : "cap", 1e3 * r.t_talker / (frames + 1), 1e3 * r.t_cp / (frames ? frames : 1));
    }
    free(codes);
    free(r.tlog);
    free(r.clog);
    return rc;
}

typedef struct {
    long agree, total, frames;
    double max_d, wall, talker, cp, audio_s;
    int lines, free_ok, identical;
} totals_t;

static int ref_line(pn_model *m, const char *text, int max_frames, const char *dir, int n, totals_t *T)
{
    char path[1024];
    size_t nc = 0, nt = 0, ncp = 0;
    snprintf(path, sizeof(path), "%s/%03d.codes", dir, n);
    int *ref = slurp(path, &nc);
    snprintf(path, sizeof(path), "%s/%03d.logits", dir, n);
    float *rt = slurp(path, &nt);
    snprintf(path, sizeof(path), "%s/%03d.cplogits", dir, n);
    float *rc = slurp(path, &ncp);
    const pn_q3tts_model *tm = m->tts;
    const int rf = (int)(nc / (sizeof(int) * CB)), rsteps = (int)(nt / (sizeof(float) * tm->codec_vocab));
    int ok = 0, *codes = NULL, frames = 0;
    rec_t r = { 0 };
    if (!ref || !rt || !rc || rf < 1 || rsteps < rf || ncp != sizeof(float) * (size_t)rf * (CB - 1) * tm->cp.vocab ||
        rec_init(&r, tm, rf + 1 > max_frames ? rf + 1 : max_frames) != 0) {
        printf("%03d: no usable dump\n", n);
        goto out;
    }
    /* free run, capped one past the dump (at its cap when it had one) */
    double t0 = now_s();
    if (run(m, text, rsteps == rf ? rf : rf + 1, &r, NULL, 0, &codes, &frames) != 0)
        goto out;
    double wall = now_s() - t0;
    int ff = -1, fk = -1;
    double mg_cpu = 0, mg_die = 0;
    const int capped = rsteps == rf;   /* the dump stopped at its frame cap: no eos row */
    for (int s = 0; s < rf + !capped && ff < 0; s++)
        for (int k = 0; k < (s < rf ? CB : 1); k++) {
            int want = s < rf ? ref[(size_t)s * CB + k] : tm->codec_eos;
            int got = s < frames ? codes[(size_t)s * CB + k] : (s == frames ? tm->codec_eos : -1);
            if (want != got) {
                ff = s;
                fk = k;
                const float *lc = k == 0 ? rt + (size_t)s * r.tv : rc + ((size_t)s * (CB - 1) + k - 1) * r.cv;
                const float *ld = k == 0 ? r.tlog + (size_t)s * r.tv : r.clog + ((size_t)s * (CB - 1) + k - 1) * r.cv;
                pick(lc, k == 0 ? r.tv : r.cv, k, r.eos, &mg_cpu);
                if (s < r.steps)
                    pick(ld, k == 0 ? r.tv : r.cv, k, r.eos, &mg_die);
                break;
            }
        }
    int free_ok = ff < 0 || mg_cpu < TIE || mg_die < TIE;
    if (ff < 0)
        printf("%03d: free IDENTICAL (%d frames)", n, rf);
    else
        printf("%03d: free %s at frame %d codebook %d of %d (top-2 margin cpu %.3g die %.3g)", n,
               free_ok ? "near tie" : "DIFFERS", ff, fk, rf, mg_cpu, mg_die);
    printf(", %.1f ms/frame talker, %.1f code predictor, RTF %.2f\n", 1e3 * r.t_talker / (frames + 1),
           1e3 * r.t_cp / (frames ? frames : 1), wall / ((frames ? frames : 1) / 12.5));
    T->free_ok += free_ok;
    T->identical += ff < 0;
    T->wall += wall;
    T->talker += r.t_talker;
    T->cp += r.t_cp;
    T->audio_s += frames / 12.5;
    T->frames += frames;
    free(codes);
    codes = NULL;
    /* teacher forced on the dump's codes */
    r.ref = ref;
    r.rtlog = rt;
    r.rclog = rc;
    r.ref_frames = rf;
    r.ref_steps = rsteps > rf ? rf + 1 : rf;
    if (run(m, text, rf + 1, &r, ref, rf, &codes, &frames) != 0)
        goto out;
    printf("     forced: %ld / %ld steps agree, max |logit d| %.3g\n", r.agree, r.total, r.max_d);
    T->agree += r.agree;
    T->total += r.total;
    T->max_d = r.max_d > T->max_d ? r.max_d : T->max_d;
    ok = 1;
out:
    T->lines++;
    free(codes);
    free(ref);
    free(rt);
    free(rc);
    free(r.tlog);
    free(r.clog);
    return ok ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc < 5 || (strcmp(argv[3], "--dump") != 0 && strcmp(argv[3], "--ref") != 0)) {
        fprintf(stderr, "usage: qwen3tts_cuda_check <model.gguf> <lines.txt> --dump|--ref <dir> [max_frames]\n");
        return 2;
    }
    const int dump = strcmp(argv[3], "--dump") == 0;
    int max_frames = argc > 5 ? atoi(argv[5]) : 400;
    if (max_frames < 1 || max_frames >= MAX_STEPS)
        max_frames = 400;
    /* the talker's KV ring sized to these lines (short prompts) + the frame cap, not one utterance's maximum */
    pn_load_opts lo = { .cpu_only = dump, .ctx_cap = 512 + max_frames + 1 };
    double t0 = now_s();
    pn_model *m = pn_load_ex(argv[1], &lo);
    if (!m || !m->tts) {
        fprintf(stderr, "not a Qwen3-TTS model: %s\n", pn_load_refusal_last());
        return 1;
    }
    const pn_q3tts_model *tm = m->tts;
    printf("loaded in %.1f s: talker + code predictor %s\n", now_s() - t0, tm->cp_dev ? "on the die" : "on the CPU");
    if (!dump && !tm->cp_dev && !getenv("Q3T_CHECK_ALLOW_CPU")) {   /* cp_dev is set only when the talker went on a die */
        fprintf(stderr, "--ref needs the talker and the code predictor on a die\n");
        pn_model_free(m);
        return 1;
    }
    FILE *lf = fopen(argv[2], "r");
    char line[2048];
    int n = 0, bad = 0;
    totals_t T = { 0 };
    while (lf && fgets(line, sizeof(line), lf)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0])
            continue;
        n++;
        bad += (dump ? dump_line(m, line, max_frames, argv[4], n) : ref_line(m, line, max_frames, argv[4], n, &T)) != 0;
    }
    if (lf)
        fclose(lf);
    int pass = !bad && n > 0;
    if (!dump) {
        double agree = T.total ? (double)T.agree / (double)T.total : 0.0;
        pass = pass && T.free_ok == T.lines && agree >= 0.999;
        printf("TOTAL %d lines: free identical %d, near tie %d, differ %d; forced %.4f%% of %ld steps, max |logit d| "
               "%.3g; %ld frames, talker %.1f ms/frame, code predictor %.1f ms/frame, RTF %.3f -> %s\n",
               T.lines, T.identical, T.free_ok - T.identical, T.lines - T.free_ok, 100.0 * agree, T.total, T.max_d,
               T.frames, T.frames ? 1e3 * T.talker / T.frames : 0.0, T.frames ? 1e3 * T.cp / T.frames : 0.0,
               T.audio_s > 0 ? T.wall / T.audio_s : 0.0, pass ? "PASS" : "FAIL");
    }
    pn_model_free(m);
    return pass ? 0 : 1;
}
