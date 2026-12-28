/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_g1c.c
 * @brief  The K80 Qwen3-ASR parity gate (G1c): one model load transcribes a clip list on the CPU oracle or on
 *         ONE die, then a compare of two runs gives the verdict.
 * @status Done.
 * @issues None
 * @todo   None
 *
 *   asr_g1c run --model M --list L --out DIR [--cpu] [--max-tokens N]
 *       L: one clip per line, "<id>\t<16-bit / float WAV path>[\t...]". Loads M once (--cpu: the CPU oracle,
 *       profile "cpu"; else the default placement, which must put the decoder and the encoder on the die),
 *       transcribes every clip raw (no repetition fix) with PN_ASR_DUMP=DIR/<id> (mel, encoder output, step-0
 *       logits) and writes DIR/results.tsv: id, tokens, seconds, escaped text. Prints the load time and the
 *       host RSS peak after the load and at the end.
 *   asr_g1c compare --ref DIR --got DIR
 *       Per clip: text and token count equal; step-0 logits: same argmax, max |d| / max |ref|, and the
 *       perplexity ratio of the ref's step-0 token, exp(log p_ref(t) - log p_got(t)); encoder output max
 *       |d| / max |ref|. PASS when every clip is identical, every argmax agrees and every ratio is within
 *       PARITY_GATE_MAX_PPL_RATIO (tests/parity_gate_criteria.h). Before the verdict the compare proves it can
 *       fail: the ref against itself with one text byte changed, and with the step-0 token's logit moved, must
 *       both fail. Exit 0 PASS, 1 FAIL, 2 usage or a missing file.
 *
 * Red proof: the run on a die with a broken decoder (-DPN_LLAMA_CUDA_RED=1) must FAIL the compare
 * (tests/run_asr_g1c_gate.sh). Not in the suite (real model; die).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/models/qwen3_asr_load.h"
#include "parity_gate_criteria.h"

#define MAX_CLIPS 256
#define TEXT_CAP 8192

typedef struct {
    char id[128];
    int n_tokens;
    char text[TEXT_CAP];
} clip;

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static double rss_peak_mb(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return u.ru_maxrss / 1048576.0;
#else
    return u.ru_maxrss / 1024.0;
#endif
}

static unsigned char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = NULL;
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

/* Text with tab, newline and backslash escaped, so a result is one line. */
static void escape(const char *s, char *out, size_t cap)
{
    size_t o = 0;
    for (; *s && o + 3 < cap; s++) {
        char e = *s == '\t' ? 't' : *s == '\n' ? 'n' : *s == '\\' ? '\\' : 0;
        if (e) {
            out[o++] = '\\';
            out[o++] = e;
        } else {
            out[o++] = *s;
        }
    }
    out[o] = 0;
}

static int cmd_run(const char *model, const char *list, const char *out, int cpu, int max_tokens)
{
    FILE *lf = fopen(list, "r");
    if (!lf) {
        fprintf(stderr, "asr_g1c: cannot read %s\n", list);
        return 2;
    }
    mkdir(out, 0755);
    double t0 = now_s();
    char err[256];
    pn_open_opts oo = { cpu ? "cpu" : NULL, 0, NULL, NULL, NULL };
    pn_model *m = pn_open(model, &oo, err, sizeof err);
    if (!m) {
        fprintf(stderr, "asr_g1c: %s\n", err);
        fclose(lf);
        return 1;
    }
    double load_s = now_s() - t0;
    const pn_qwen3_asr_model *asr = m->asr;
    int gpu = 0;
#ifdef USE_CUDA
    gpu = pn_llama_model_gpu_loaded(m);
#endif
    int on_die = gpu && asr && asr->ops && strcmp(asr->ops->name, "cuda") == 0;
    printf("load %.1f s, host RSS peak %.0f MB, %s\n", load_s, rss_peak_mb(),
           on_die ? "decoder + encoder on the die" : gpu ? "decoder on the die, encoder on the CPU" : "CPU");
    if (!asr || (cpu ? gpu : !on_die)) {
        fprintf(stderr, "asr_g1c: wanted %s\n", cpu ? "the CPU oracle" : "the decoder and the encoder on the die");
        pn_model_free(m);
        fclose(lf);
        return 1;
    }
    pn_state *st = pn_state_new(m);
    char path[1024], line[2048], esc[2 * TEXT_CAP];
    snprintf(path, sizeof path, "%s/results.tsv", out);
    FILE *rf = st ? fopen(path, "w") : NULL;
    int n = 0, failed = 0;
    double audio = 0.0, wall = 0.0;
    while (rf && fgets(line, sizeof line, lf)) {
        char *id = strtok(line, "\t\r\n"), *wav = strtok(NULL, "\t\r\n");
        if (!id || !wav)
            continue;
        size_t nb = 0, ns = 0;
        int rate = 0;
        float *pcm = NULL;
        unsigned char *bytes = read_file(wav, &nb);
        int wrc = bytes ? pn_audio_wav_decode(bytes, nb, &pcm, &ns, &rate) : -1;
        free(bytes);
        if (wrc != 0) {
            fprintf(stderr, "asr_g1c: %s: cannot read %s as WAV\n", id, wav);
            failed++;
            continue;
        }
        snprintf(path, sizeof path, "%s/%s", out, id);
        mkdir(path, 0755);
        setenv("PN_ASR_DUMP", path, 1);
        pn_asr_opts o = { NULL, NULL, max_tokens, 1 };
        pn_asr_result r;
        double c0 = now_s();
        int rc = pn_asr_transcribe(m, st, pcm, ns, rate, &o, NULL, NULL, &r);
        double c1 = now_s() - c0;
        free(pcm);
        if (rc != 0) {
            fprintf(stderr, "asr_g1c: %s: transcribe failed\n", id);
            failed++;
            continue;
        }
        escape(r.text ? r.text : "", esc, sizeof esc);
        fprintf(rf, "%s\t%d\t%.3f\t%s\n", id, r.n_tokens, c1, esc);
        printf("  %s: %d tokens, audio %.2f s, %.2f s (encode %.2f, prefill %.2f, decode %.2f)\n", id, r.n_tokens,
               r.audio_s, c1, r.encode_s, r.prefill_s, r.decode_s);
        audio += r.audio_s;
        wall += c1;
        pn_asr_result_free(&r);
        n++;
    }
    unsetenv("PN_ASR_DUMP");
    if (rf)
        fclose(rf);
    fclose(lf);
    printf("%d clips (%d failed), audio %.1f s, wall %.1f s, RTF %.3f, host RSS peak %.0f MB\n", n, failed, audio,
           wall, wall / (audio > 0 ? audio : 1), rss_peak_mb());
    pn_state_free(st);
    pn_model_free(m);
    return rf && failed == 0 && n > 0 ? 0 : 1;
}

static int read_results(const char *dir, clip *c, int cap)
{
    char path[1024], line[3 * TEXT_CAP];
    snprintf(path, sizeof path, "%s/results.tsv", dir);
    FILE *f = fopen(path, "r");
    int n = 0;
    while (f && n < cap && fgets(line, sizeof line, f)) {
        char *id = strtok(line, "\t"), *tok = strtok(NULL, "\t"), *sec = strtok(NULL, "\t"),
             *text = strtok(NULL, "\r\n");
        if (!id || !tok || !sec)
            continue;
        snprintf(c[n].id, sizeof c[n].id, "%s", id);
        c[n].n_tokens = atoi(tok);
        snprintf(c[n].text, sizeof c[n].text, "%s", text ? text : "");
        n++;
    }
    if (f)
        fclose(f);
    return f ? n : -1;
}

static float *read_f32(const char *dir, const char *id, const char *name, size_t *n)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s/%s", dir, id, name);
    size_t nb = 0;
    float *v = (float *)read_file(path, &nb);
    *n = nb / sizeof(float);
    return v;
}

static int argmax(const float *v, size_t n)
{
    size_t b = 0;
    for (size_t i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return (int)b;
}

static double log_softmax_at(const float *v, size_t n, int t)
{
    double mx = v[0], s = 0.0;
    for (size_t i = 1; i < n; i++)
        if (v[i] > mx)
            mx = v[i];
    for (size_t i = 0; i < n; i++)
        s += exp((double)v[i] - mx);
    return (double)v[t] - mx - log(s);
}

/* The build is -ffast-math: non-finite values are found by their bits, not by isnan / INFINITY. */
#define BIG 1e30
static int finite_at(const float *p)   /* reads the stored bytes: a float argument is assumed finite */
{
    uint32_t b;
    memcpy(&b, p, sizeof b);
    return (b & 0x7f800000u) != 0x7f800000u;
}

static double max_rel(const float *a, const float *b, size_t n)
{
    double d = 0.0, mag = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!finite_at(&a[i]) || !finite_at(&b[i]))
            return BIG;
        double e = fabs((double)a[i] - b[i]);
        if (e > d)
            d = e;
        if (fabs(a[i]) > mag)
            mag = fabs(a[i]);
    }
    return d / (mag + 1e-30);
}

static int clip_same(const clip *a, const clip *b)
{
    return a->n_tokens == b->n_tokens && strcmp(a->text, b->text) == 0;
}

/* One clip's step-0 logits: argmax agreement and the ref token's perplexity ratio. */
static int logits_ok(const float *r, const float *g, size_t n, double *ratio)
{
    int t = argmax(r, n);
    *ratio = BIG;
    for (size_t i = 0; i < n; i++)
        if (!finite_at(&r[i]) || !finite_at(&g[i]))
            return 0;
    *ratio = exp(log_softmax_at(r, n, t) - log_softmax_at(g, n, t));
    return argmax(g, n) == t && *ratio <= PARITY_GATE_MAX_PPL_RATIO;
}

static int cmd_compare(const char *ref, const char *got)
{
    static clip rc[MAX_CLIPS], gc[MAX_CLIPS];
    int nr = read_results(ref, rc, MAX_CLIPS), ng = read_results(got, gc, MAX_CLIPS);
    if (nr <= 0 || ng < 0) {
        fprintf(stderr, "asr_g1c: no results in %s or %s\n", ref, got);
        return 2;
    }
    int identical = 0, logits_pass = 0, can_fail = nr > 0;
    double worst_ratio = 1.0, worst_logit = 0.0, worst_enc = 0.0;
    for (int i = 0; i < nr; i++) {
        const clip *g = NULL;
        for (int j = 0; j < ng && !g; j++)
            if (strcmp(gc[j].id, rc[i].id) == 0)
                g = &gc[j];
        int same = g && clip_same(&rc[i], g);
        size_t nl = 0, ml = 0, ne = 0, me = 0;
        float *lr = read_f32(ref, rc[i].id, "logits0.f32", &nl);
        float *lg = g ? read_f32(got, g->id, "logits0.f32", &ml) : NULL;
        float *er = read_f32(ref, rc[i].id, "enc_out.f32", &ne);
        float *eg = g ? read_f32(got, g->id, "enc_out.f32", &me) : NULL;
        double ratio = BIG, dl = BIG, de = BIG;
        int lok = lr && lg && nl == ml && nl > 0 && logits_ok(lr, lg, nl, &ratio);
        if (lr && lg && nl == ml && nl > 0)
            dl = max_rel(lr, lg, nl);
        if (er && eg && ne == me && ne > 0)
            de = max_rel(er, eg, ne);
        /* The compare can fail: a changed text byte and a moved step-0 logit each must. */
        if (i == 0 && lr && nl > 0) {
            static clip bad;
            bad = rc[i];
            bad.text[0] = bad.text[0] == 'x' ? 'y' : 'x';
            bad.text[1] = rc[i].text[0] ? bad.text[1] : 0;
            float *moved = malloc(nl * sizeof(float));
            double rr = 0.0;
            if (moved) {   /* the step-0 token just below the runner-up */
                memcpy(moved, lr, nl * sizeof(float));
                int t = argmax(lr, nl);
                moved[t] = -3.0e38f;
                moved[t] = moved[argmax(moved, nl)] - 1e-3f;
            }
            can_fail = clip_same(&rc[i], &rc[i]) && !clip_same(&rc[i], &bad) && moved &&
                       !logits_ok(lr, moved, nl, &rr) && logits_ok(lr, lr, nl, &rr) && fabs(rr - 1.0) < 1e-9;
            free(moved);
        }
        identical += same;
        logits_pass += lok;
        if (ratio > worst_ratio)
            worst_ratio = ratio;
        if (dl > worst_logit)
            worst_logit = dl;
        if (de > worst_enc)
            worst_enc = de;
        printf("  %-24s %s  tokens %4d/%-4d  step-0 %s ratio %.6f  logits max|d|/max %.2e  enc %.2e\n", rc[i].id,
               same ? "identical" : "DIFFER   ", rc[i].n_tokens, g ? g->n_tokens : -1, lok ? "ok" : "BAD", ratio, dl,
               de);
        if (!same && g)
            printf("      ref: %s\n      got: %s\n", rc[i].text, g->text);
        free(lr);
        free(lg);
        free(er);
        free(eg);
    }
    int pass = can_fail && identical == nr && logits_pass == nr;
    printf("transcripts identical %d/%d, step-0 ok %d/%d (ratio bound %.2f), worst ratio %.6f, worst logits "
           "%.2e, worst encoder %.2e, compare can fail: %s\n",
           identical, nr, logits_pass, nr, PARITY_GATE_MAX_PPL_RATIO, worst_ratio, worst_logit, worst_enc,
           can_fail ? "yes" : "NO");
    printf("VERDICT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *list = NULL, *out = NULL, *ref = NULL, *got = NULL;
    int cpu = 0, max_tokens = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--cpu") == 0)
            cpu = 1;
        else if (!v)
            break;
        else if (strcmp(a, "--model") == 0)
            model = argv[++i];
        else if (strcmp(a, "--list") == 0)
            list = argv[++i];
        else if (strcmp(a, "--out") == 0)
            out = argv[++i];
        else if (strcmp(a, "--ref") == 0)
            ref = argv[++i];
        else if (strcmp(a, "--got") == 0)
            got = argv[++i];
        else if (strcmp(a, "--max-tokens") == 0)
            max_tokens = atoi(argv[++i]);
    }
    if (argc > 1 && strcmp(argv[1], "run") == 0 && model && list && out)
        return cmd_run(model, list, out, cpu, max_tokens);
    if (argc > 1 && strcmp(argv[1], "compare") == 0 && ref && got)
        return cmd_compare(ref, got);
    fprintf(stderr, "usage: asr_g1c run --model M --list L --out DIR [--cpu] [--max-tokens N]\n"
                    "       asr_g1c compare --ref DIR --got DIR\n");
    return 2;
}
