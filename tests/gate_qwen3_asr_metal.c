/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gate_qwen3_asr_metal.c
 * @brief  Opt-in parity run of profile mac-metal-bf16 on a real Qwen3-ASR model and a list of clips: ONE load, each
 *         clip encoded and transcribed on the CPU table and on the Metal table of that same model (the tables share
 *         the weights), then per clip the worst |delta| of the encoder output, whether the transcripts match, and
 *         each table's encode / prefill / decode seconds. Not in the test suite (it needs the model; run it under a
 *         memory guard).
 *
 * Usage: gate_qwen3_asr_metal MODEL CLIPS.tsv [--ctx N] [--tol T]
 *   CLIPS.tsv: "id<TAB>path.wav" per line. The CPU table is the host's (cpu-blas; PN_ASR_REF=1 = the C reference).
 *   --ctx: the KV ring (default 2000). --tol: the encoder bar (default 1e-3).
 *   --dump: PN_ASR_DUMP dirs DIR/cpu|metal/<id>, for the step-0 logits delta and, where the texts differ, the CPU's
 *   top-2 gap at the first differing step. Prints a table and `@assay` lines; exits 1 unless every encoder delta
 *   is within the bar, at least n - 1 transcripts are identical, and every mismatch is a near tie (gap < 0.01).
 *   --only cpu|metal: one path only (profile mac-bf16 or mac-metal-bf16), one pass per clip, rows {id, ref, hyp,
 *   audio_s, wall_s, encode_s, prefill_s, decode_s, tokens} to --out (CLIPS.tsv's third column = ref), RTF p50 / p95.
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

#include "../include/moltra.h"
#include "../src/audio/log_mel.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/models/qwen3_asr_load.h"

#define MAX_CLIPS 512

typedef struct {
    char id[128], path[1024], ref[2048];   /* ref: the TSV's third column (may be empty) */
    float *pcm;          /* 16 kHz */
    size_t n;
    float *enc;          /* the CPU profile's encoder output */
    int n_tok;
    char *text[2];
    double t[2][3];      /* encode / prefill / decode seconds per path */
    double logit0, gap;  /* step-0 logits worst |delta|; the CPU top-2 gap at the first differing step */
    int gap_step;
} clip;

static int read_clip(clip *c)
{
    FILE *f = fopen(c->path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = sz > 0 ? malloc((size_t)sz) : NULL;
    int ok = b && fread(b, 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    ok = ok && pn_audio_wav_decode(b, (size_t)sz, &pcm, &n, &rate) == 0;
    free(b);
    if (ok && rate != 16000) {
        float *r = NULL;
        ok = pn_audio_resample_16k(pcm, n, rate, &r, &n) == 0;
        free(pcm);
        pcm = r;
    }
    c->pcm = ok ? pcm : NULL;
    c->n = ok ? n : 0;
    return ok ? 0 : -1;
}

/* The model's encoder output for a clip (caller frees). */
static float *encode(pn_model *m, const clip *c, int *n_tok)
{
    const pn_qwen3_asr_model *a = m->asr;
    const pn_asr_hparams *hp = &a->hp;
    size_t frames = pn_log_mel_frames(c->n, hp->hop);
    float *mel = malloc((size_t)hp->n_mels * frames * sizeof(float));
    float *e = malloc((frames / (size_t)hp->chunk_frames + 1) * PN_ASR_CHUNK_TOKENS * (size_t)hp->out_dim * sizeof(float));
    int ok = mel && e && pn_log_mel(c->pcm, c->n, hp->sample_rate, hp->n_fft, hp->hop, hp->n_mels, mel) == 0 &&
             pn_asr_encode(a->ops ? a->ops : pn_asr_ops_host(), hp, &a->enc, mel, (int)frames, e, n_tok) == 0;
    free(mel);
    if (!ok)
        free(e);
    return ok ? e : NULL;
}

static pn_model *load(const char *path, const char *profile, int ctx)
{
    char err[512];
    pn_open_opts o = { .profile = profile, .ctx_cap = ctx };
    pn_model *m = pn_open(path, &o, err, sizeof err);
    pn_model_status s;
    if (!m)
        fprintf(stderr, "load %s: %s\n", profile, err);
    else if (pn_model_status_get(m, &s) == 0)
        printf("loaded %s: backend %s%s%s\n", profile, s.backend, s.backend_note[0] ? ", " : "", s.backend_note);
    return m;
}

/* PN_ASR_DUMP for one (table, clip): DUMP/<cpu|metal>/<id> (made), or unset without --dump. */
static void dump_dir(const char *dump, int k, const char *id, char *dir, size_t cap)
{
    dir[0] = '\0';
    if (!dump) {
        unsetenv("PN_ASR_DUMP");
        return;
    }
    snprintf(dir, cap, "%s/%s", dump, k ? "metal" : "cpu");
    mkdir(dump, 0755);
    mkdir(dir, 0755);
    snprintf(dir, cap, "%s/%s/%s", dump, k ? "metal" : "cpu", id);
    mkdir(dir, 0755);
    setenv("PN_ASR_DUMP", dir, 1);
}

static float *read_f32(const char *dir, const char *name, size_t *n)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    float *v = NULL;
    *n = 0;
    if (f && fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        rewind(f);
        v = sz > 0 ? malloc((size_t)sz) : NULL;
        *n = v && fread(v, 1, (size_t)sz, f) == (size_t)sz ? (size_t)sz / sizeof(float) : 0;
    }
    if (f)
        fclose(f);
    return v;
}

/* The CPU run's top-2 gap at the first step whose chosen token differs between the two steps.txt (-1: none). */
static double first_diff_gap(const char *d0, const char *d1, int *step)
{
    char p0[1400], p1[1400], l0[256], l1[256];
    snprintf(p0, sizeof p0, "%s/steps.txt", d0);
    snprintf(p1, sizeof p1, "%s/steps.txt", d1);
    FILE *a = fopen(p0, "r"), *b = fopen(p1, "r");
    double gap = -1.0;
    while (a && b && fgets(l0, sizeof l0, a) && fgets(l1, sizeof l1, b)) {
        int s0, t0, s1, t1, u0;
        double v0, w0, g0;
        if (sscanf(l0, "%d %d %lf %d %lf %lf", &s0, &t0, &v0, &u0, &w0, &g0) != 6 || sscanf(l1, "%d %d", &s1, &t1) != 2)
            break;
        if (t0 != t1) {
            gap = g0;
            *step = s0;
            break;
        }
    }
    if (a)
        fclose(a);
    if (b)
        fclose(b);
    return gap;
}

/* One clip on both paths of the same model: k = 0 the CPU (the host encoder table, PN_ASR_REF=1 = the reference,
 * and the CPU decoder), k = 1 Metal (the model's encoder table and forward). *worst = the encoder outputs' worst
 * |delta|; with `dump` also the step-0 logits' worst |delta| and, when the texts differ, the CPU's top-2 gap there. */
static int run_clip(pn_model *m, pn_state *st, clip *c, double *worst, const char *dump)
{
    pn_qwen3_asr_model *a = m->asr;
    const pn_asr_ops *metal = a->ops;
    pn_forward_fn metal_fwd = m->forward;
    size_t od = (size_t)a->hp.out_dim;
    int n0 = 0, n1 = 0;
    a->ops = NULL;
    float *e0 = encode(m, c, &n0);
    a->ops = metal;
    float *e1 = encode(m, c, &n1);
    double w = e0 && e1 && n0 == n1 ? 0.0 : 1e30;
    for (size_t j = 0; w < 1e30 && j < (size_t)n0 * od; j++)
        w = fmax(w, fabs((double)e1[j] - (double)e0[j]));
    *worst = w;
    c->n_tok = n0;
    free(e0);
    free(e1);
    char dir[2][1400];
    for (int k = 0; k < 2; k++) {
        pn_asr_opts o = { NULL, NULL, 0, 0 };
        pn_asr_result r;
        memset(&r, 0, sizeof r);
        a->ops = k ? metal : NULL;
        m->forward = k ? metal_fwd : pn_llama_forward;
        dump_dir(dump, k, c->id, dir[k], sizeof dir[k]);
        int rc = pn_asr_transcribe(m, st, c->pcm, c->n, 16000, &o, NULL, NULL, &r);
        a->ops = metal;
        m->forward = metal_fwd;
        if (rc != 0)
            return -1;
        c->text[k] = strdup(r.text ? r.text : "");
        c->t[k][0] = r.encode_s;
        c->t[k][1] = r.prefill_s;
        c->t[k][2] = r.decode_s;
        pn_asr_result_free(&r);
    }
    unsetenv("PN_ASR_DUMP");
    c->logit0 = -1.0;
    c->gap = -1.0;
    if (dump) {
        size_t na = 0, nb = 0;
        float *la = read_f32(dir[0], "logits0.f32", &na), *lb = read_f32(dir[1], "logits0.f32", &nb);
        for (size_t j = 0; la && lb && na == nb && j < na; j++)
            c->logit0 = fmax(c->logit0, fabs((double)la[j] - (double)lb[j]));
        free(la);
        free(lb);
        if (strcmp(c->text[0], c->text[1]) != 0)
            c->gap = first_diff_gap(dir[0], dir[1], &c->gap_step);
    }
    return 0;
}

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\')
            fprintf(f, "\\%c", ch);
        else if (ch < 0x20)
            fprintf(f, "\\u%04x", ch);
        else
            fputc(ch, f);
    }
    fputc('"', f);
}

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* --only: one path (cpu = profile mac-bf16, metal = mac-metal-bf16), every clip transcribed once; per-clip rows
 * {id, ref, hyp, audio_s, wall_s, encode_s, prefill_s, decode_s} to `out` (the WER scorer's input), RTF = the
 * three stages over the audio, p50 / p95 over the clips. */
static int run_only(const char *model, int metal, int ctx, clip *cl, int n, const char *out)
{
    pn_model *m = load(model, metal ? "mac-metal-bf16" : "mac-bf16", ctx);
    pn_state *st = m ? pn_state_new(m) : NULL;
    pn_model_status ms;
    if (m && metal && (pn_model_status_get(m, &ms) != 0 || strcmp(ms.backend, "metal") != 0)) {
        fprintf(stderr, "--only metal: the load is not on Metal (%s); refusing to time it as Metal\n",
                ms.backend_note[0] ? ms.backend_note : ms.backend);
        return 2;
    }
    FILE *o = out ? fopen(out, "w") : NULL;
    double *rtf = malloc((size_t)(n ? n : 1) * sizeof(double)), tot[3] = { 0 }, audio = 0.0;
    if (!st || !rtf || (out && !o))
        return 2;
    for (int i = 0; i < n; i++) {
        pn_asr_opts op = { NULL, NULL, 0, 0 };
        pn_asr_result r;
        memset(&r, 0, sizeof r);
        if (pn_asr_transcribe(m, st, cl[i].pcm, cl[i].n, 16000, &op, NULL, NULL, &r) != 0) {
            fprintf(stderr, "%s failed\n", cl[i].id);
            return 2;
        }
        double a = (double)cl[i].n / 16000.0, w = r.encode_s + r.prefill_s + r.decode_s;
        rtf[i] = w / a;
        audio += a;
        tot[0] += r.encode_s;
        tot[1] += r.prefill_s;
        tot[2] += r.decode_s;
        if (o) {
            fprintf(o, "{\"id\":");
            json_str(o, cl[i].id);
            fprintf(o, ",\"ref\":");
            json_str(o, cl[i].ref);
            fprintf(o, ",\"hyp\":");
            json_str(o, r.text ? r.text : "");
            fprintf(o, ",\"audio_s\":%.3f,\"wall_s\":%.4f,\"encode_s\":%.4f,\"prefill_s\":%.4f,\"decode_s\":%.4f,"
                       "\"tokens\":%d}\n", a, w, r.encode_s, r.prefill_s, r.decode_s, r.n_tokens);
            fflush(o);
        }
        pn_asr_result_free(&r);
    }
    qsort(rtf, (size_t)n, sizeof(double), cmp_dbl);
    double p50 = n ? rtf[(n - 1) / 2] : 0.0, p95 = n ? rtf[(int)ceil(0.95 * n) - 1] : 0.0;
    const char *k = metal ? "metal" : "cpu";
    printf("%s: %d clips, audio %.1f s: encode %.1f s, prefill %.1f s, decode %.1f s; RTF p50 %.3f p95 %.3f all %.3f\n", k,
           n, audio, tot[0], tot[1], tot[2], p50, p95, (tot[0] + tot[1] + tot[2]) / audio);
    printf("@assay result %s_rtf_p50=%.4f %s_rtf_p95=%.4f %s_rtf_all=%.4f %s_encode_s=%.2f %s_prefill_s=%.2f "
           "%s_decode_s=%.2f clips=%d audio_s=%.1f\n@assay done\n", k, p50, k, p95, k, (tot[0] + tot[1] + tot[2]) / audio,
           k, tot[0], k, tot[1], k, tot[2], n, audio);
    if (o)
        fclose(o);
    free(rtf);
    pn_state_free(st);
    pn_model_free(m);
    return 0;
}

int main(int argc, char **argv)
{
    int ctx = 2000;
    double tol = 1e-3;
    const char *dump = NULL, *only = NULL, *out = NULL;
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL CLIPS.tsv [--ctx N] [--tol T] [--dump DIR] [--only cpu|metal --out ROWS.jsonl]\n", argv[0]);
        return 2;
    }
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ctx"))
            ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--tol"))
            tol = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--dump"))
            dump = argv[i + 1];
        else if (!strcmp(argv[i], "--only"))
            only = argv[i + 1];
        else if (!strcmp(argv[i], "--out"))
            out = argv[i + 1];
    }
    static clip cl[MAX_CLIPS];
    int n = 0;
    FILE *f = fopen(argv[2], "r");
    char line[2048];
    while (f && n < MAX_CLIPS && fgets(line, sizeof line, f)) {
        char *tab = strchr(line, '\t');
        if (!tab)
            continue;
        *tab = '\0';
        tab[strcspn(tab + 1, "\r\n") + 1] = '\0';
        char *tab2 = strchr(tab + 1, '\t');
        if (tab2)
            *tab2++ = '\0';
        snprintf(cl[n].id, sizeof cl[n].id, "%s", line);
        snprintf(cl[n].path, sizeof cl[n].path, "%s", tab + 1);
        snprintf(cl[n].ref, sizeof cl[n].ref, "%s", tab2 ? tab2 : "");
        if (read_clip(&cl[n]) != 0) {
            fprintf(stderr, "cannot read %s\n", cl[n].path);
            return 2;
        }
        n++;
    }
    if (f)
        fclose(f);
    if (only)
        return run_only(argv[1], !strcmp(only, "metal"), ctx, cl, n, out);
    pn_model *m = load(argv[1], "mac-metal-bf16", ctx);
    pn_state *st = m ? pn_state_new(m) : NULL;
    if (!st || !((pn_qwen3_asr_model *)m->asr)->ops) {
        fprintf(stderr, "no Metal encoder on this load\n");
        return 2;
    }
    double worst[MAX_CLIPS];
    for (int i = 0; i < n; i++)
        if (run_clip(m, st, &cl[i], &worst[i], dump) != 0) {
            fprintf(stderr, "%s failed\n", cl[i].id);
            return 2;
        }
    int same = 0, over = 0, ties = 0;
    double max_w = 0.0, max_l0 = 0.0, tot[2][3] = { { 0 } }, audio = 0.0;
    const char *name[2] = { getenv("PN_ASR_REF") && !strcmp(getenv("PN_ASR_REF"), "1") ? "cpu reference" : "cpu",
                            "metal" };
    printf("%-36s %6s %10s %10s %5s %14s  %s\n", "clip", "tokens", "max|d|enc", "max|d|lg0", "text", "cpu gap@step",
           "metal text (when it differs)");
    for (int i = 0; i < n; i++) {
        int eq = !strcmp(cl[i].text[0], cl[i].text[1]);
        same += eq;
        over += worst[i] > tol;
        max_w = fmax(max_w, worst[i]);
        max_l0 = fmax(max_l0, cl[i].logit0);
        ties += !eq && cl[i].gap >= 0.0 && cl[i].gap < 0.01;
        char g[32] = "";
        if (!eq && cl[i].gap >= 0.0)
            snprintf(g, sizeof g, "%.4f@%d", cl[i].gap, cl[i].gap_step);
        audio += (double)cl[i].n / 16000.0;
        for (int k = 0; k < 2; k++)
            for (int s = 0; s < 3; s++)
                tot[k][s] += cl[i].t[k][s];
        printf("%-36s %6d %10.3g %10.3g %5s %14s  %s\n", cl[i].id, cl[i].n_tok, worst[i], cl[i].logit0,
               eq ? "same" : "DIFF", g, eq ? "" : cl[i].text[1]);
        if (!eq)
            printf("%-36s %6s %10s %10s %5s %14s  %s\n", "", "", "", "", "cpu", "", cl[i].text[0]);
    }
    int pass = over == 0 && same >= n - 1 && same + ties == n;
    printf("encoder: %d / %d clips within %.3g (worst %.3g); step-0 logits worst %.3g; transcripts identical %d / %d, "
           "near ties %d; %s\n", n - over, n, tol, max_w, max_l0, same, n, ties, pass ? "PASS" : "FAIL");
    for (int k = 0; k < 2; k++)
        printf("%-14s audio %.1f s: encode %.2f s, prefill %.2f s, decode %.2f s, RTF %.3f\n", name[k], audio, tot[k][0],
               tot[k][1], tot[k][2], (tot[k][0] + tot[k][1] + tot[k][2]) / audio);
    printf("@assay result enc_max_abs=%.6g logits0_max_abs=%.6g enc_clips_over=%d text_same=%d near_ties=%d clips=%d\n",
           max_w, max_l0, over, same, ties, n);
    for (int k = 0; k < 2; k++)
        printf("@assay result %s_rtf=%.4f %s_encode_s=%.3f %s_prefill_s=%.3f %s_decode_s=%.3f\n", k ? "metal" : "cpu",
               (tot[k][0] + tot[k][1] + tot[k][2]) / audio, k ? "metal" : "cpu", tot[k][0], k ? "metal" : "cpu",
               tot[k][1], k ? "metal" : "cpu", tot[k][2]);
    printf("@assay done status=%s\n", pass ? "ok" : "fail");
    pn_state_free(st);
    pn_model_free(m);
    return pass ? 0 : 1;
}
