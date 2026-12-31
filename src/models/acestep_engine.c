/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_engine.c
 * @brief  An ACE-Step model directory as an engine model, and pn_music_generate (see acestep_engine.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "acestep_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../../include/moltra.h"
#include "../core/pn_log.h"
#include "acestep_song.h"

#define RTF_KEEP 64  /* songs the median is taken over */

typedef struct {
    pn_acestep_model m;
    uint64_t bytes;
    double rtf[RTF_KEEP], rtf_last, audio_total;
    int n_rtf;
} ace_engine;

static const char *const PARTS[] = { PN_ACE_DIT_FILE, PN_ACE_TE_FILE, PN_ACE_VAE_FILE, PN_ACE_LM_FILE };

/* Size of dir/name or dir/name.ingot (0 when neither). */
static uint64_t part_bytes(const char *dir, const char *name)
{
    char p[4096];
    struct stat st;
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    if (stat(p, &st) == 0 && S_ISREG(st.st_mode))
        return (uint64_t)st.st_size;
    snprintf(p, sizeof(p), "%s/%s.ingot", dir, name);
    return stat(p, &st) == 0 && S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
}

int pn_acestep_is_model_dir(const char *path)
{
    struct stat st;
    return path && stat(path, &st) == 0 && part_bytes(path, PN_ACE_DIT_FILE) > 0;  /* a file has no parts below it */
}

static tm_tensor *no_token_forward(pn_model *model, uint32_t token, pn_state *state)
{
    (void)model, (void)token, (void)state;
    pn_logf("engine: an ACE-Step model makes songs (pn_music_generate, moltra music), not tokens\n");
    return NULL;
}

pn_model *pn_acestep_engine_load(const char *path, int threads)
{
    return pn_acestep_engine_load_on(path, threads, -1);
}

pn_model *pn_acestep_engine_load_on(const char *path, int threads, int die)
{
    pn_model *model = calloc(1, sizeof(*model));
    ace_engine *e = calloc(1, sizeof(*e));
    pn_ace_backend be;
    char why[256] = "";
    if (die >= 0 && pn_ace_backend_cuda(die, &be, why, sizeof(why)) != 0) {
        pn_logf("engine: ACE-Step did not load on die %d: %s\n", die, why);
        free(model), free(e);
        return NULL;
    }
    if (!model || !e || !(model->path = strdup(path)) ||
        pn_acestep_model_open_on(&e->m, path, 1, threads, PN_LLAMA_VIEW_BF16, die >= 0 ? &be : NULL) != 0) {
        if (model)
            free(model->path);
        free(model);
        free(e);
        return NULL;
    }
    for (size_t i = 0; i < sizeof(PARTS) / sizeof(PARTS[0]); i++)
        e->bytes += part_bytes(path, PARTS[i]);
    model->config.arch = PN_ARCH_ACESTEP;
    model->weights = e;
    model->forward = no_token_forward;
    return model;
}

void pn_acestep_engine_free(pn_model *model)
{
    ace_engine *e = model ? model->weights : NULL;
    if (!e)
        return;
    pn_acestep_model_close(&e->m);
    free(e);
    model->weights = NULL;
}

int pn_acestep_engine_lyric_tokens(pn_model *model, const char *lyrics)
{
    ace_engine *e = model && model->config.arch == PN_ARCH_ACESTEP ? model->weights : NULL;
    uint32_t *ids = NULL;
    int n = -1;
    if (!e || !lyrics)
        return -1;
    if (pn_ace_te_tokenize(&e->m.core.te, lyrics, 1 << 30, &ids, &n) != 0)
        return -1;
    free(ids);
    return n - 1;  /* without the end id the tokenizer appends */
}

int pn_acestep_engine_on_die(const pn_model *model)
{
    const ace_engine *e = model && model->config.arch == PN_ARCH_ACESTEP ? model->weights : NULL;
    return e && pn_acestep_on_die(&e->m.core);
}

uint64_t pn_acestep_engine_bytes(const pn_model *model)
{
    const ace_engine *e = model ? model->weights : NULL;
    return e ? e->bytes : 0;
}

static int cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

void pn_acestep_engine_rtf(const pn_model *model, double *last, double *p50, double *audio_total)
{
    const ace_engine *e = model ? model->weights : NULL;
    double s[RTF_KEEP];
    const int n = e ? (e->n_rtf < RTF_KEEP ? e->n_rtf : RTF_KEEP) : 0;
    if (n)
        memcpy(s, e->rtf, sizeof(double) * (size_t)n), qsort(s, (size_t)n, sizeof(double), cmp_d);
    *last = e ? e->rtf_last : 0;
    *p50 = n ? (n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])) : 0;
    *audio_total = e ? e->audio_total : 0;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* The caller's progress, and the seconds each stage took. */
typedef struct {
    pn_music_progress_fn fn;
    void *user;
    const char *stage;
    double t0, plan, encode, diffuse, decode;
} stage_clock;

static void close_stage(stage_clock *c, double now)
{
    double *slot = !c->stage ? NULL : strcmp(c->stage, "plan") == 0 ? &c->plan
                 : strcmp(c->stage, "encode") == 0 ? &c->encode : strcmp(c->stage, "diffuse") == 0 ? &c->diffuse
                 : &c->decode;
    if (slot)
        *slot += now - c->t0;
}

static int on_stage(const char *stage, int done, int total, void *user)
{
    stage_clock *c = user;
    if (!c->stage || strcmp(c->stage, stage) != 0) {
        const double now = now_s();
        close_stage(c, now);
        c->stage = stage, c->t0 = now;
    }
    return c->fn ? c->fn(stage, done, total, c->user) : 0;
}

static int invalid(char *err, size_t cap, const char *why)
{
    if (err && cap)
        snprintf(err, cap, "%s", why);
    return PN_MUSIC_GEN_INVALID;
}

int pn_music_generate(pn_model *model, const pn_music_req *q, pn_music_progress_fn progress, void *user,
                      pn_music_result *out, char *err, size_t err_cap)
{
    if (err && err_cap)
        err[0] = 0;
    if (out)
        memset(out, 0, sizeof(*out));
    if (!model || model->config.arch != PN_ARCH_ACESTEP || !q || !out)
        return invalid(err, err_cap, "not a music model");
    if (!q->prompt || !*q->prompt)
        return invalid(err, err_cap, "prompt is required");
    if (q->duration_s != 0 && (q->duration_s < 10 || q->duration_s > 600))
        return invalid(err, err_cap, "duration is 10 .. 600 seconds");
    if (q->bpm != 0 && (q->bpm < 30 || q->bpm > 300))
        return invalid(err, err_cap, "bpm is 30 .. 300");
    if (q->time_sig != 0 && q->time_sig != 2 && q->time_sig != 3 && q->time_sig != 4 && q->time_sig != 6)
        return invalid(err, err_cap, "time_sig is 2, 3, 4 or 6");
    if (q->steps < 0 || q->steps > 20 || q->shift < 0)
        return invalid(err, err_cap, "steps is 1 .. 20 and shift above 0");
    if (!model->weights)
        return invalid(err, err_cap, "the model weights are not loaded");
    ace_engine *e = model->weights;
    char ts[8] = "";
    if (q->time_sig)
        snprintf(ts, sizeof(ts), "%d", q->time_sig);
    pn_acestep_song_req r;
    pn_acestep_song_defaults(&r);
    r.prompt = (pn_ace_prompt_in){ q->prompt, q->lyrics, q->language, q->key, ts[0] ? ts : NULL, q->bpm, q->duration_s,
                                   0, NULL };
    r.plan = q->plan != 0;
    r.lm.seed = r.sample.seed = q->seed;
    if (q->steps > 0)
        r.sample.steps = q->steps;
    if (q->shift > 0)
        r.sample.shift = (float)q->shift;
    r.src = q->src_pcm, r.src_n = q->src_n, r.start_s = q->start_s, r.end_s = q->end_s, r.strength = (float)q->strength;
    r.ref = q->ref_pcm, r.ref_n = q->ref_pcm ? q->ref_n : 0;
    if (pn_acestep_song_task(&r, q->task, q->duration_s, err, err_cap) != 0)
        return PN_MUSIC_GEN_INVALID;
    stage_clock c = { progress, user, NULL, 0, 0, 0, 0, 0 };
    const double t0 = now_s();
    pn_acestep_song s;
    const int rc = pn_acestep_song_make(&e->m, &r, &s, on_stage, &c);
    close_stage(&c, now_s());
    if (rc != 0) {
        if (err && err_cap)
            snprintf(err, err_cap, "%s", rc == -2 ? "stopped" : "the song failed (see the log)");
        return rc == -2 ? PN_MUSIC_GEN_STOPPED : PN_MUSIC_GEN_ERROR;
    }
    out->pcm = s.pcm, s.pcm = NULL;
    out->n_frames = s.frames;
    out->channels = s.channels;
    out->rate = s.rate;
    out->bpm = s.plan.bpm;
    out->time_sig = s.plan.timesig ? atoi(s.plan.timesig) : 0;
    out->n_codes = s.n_codes;
    snprintf(out->key, sizeof(out->key), "%s", s.plan.keyscale ? s.plan.keyscale : "");
    snprintf(out->language, sizeof(out->language), "%s", s.plan.language ? s.plan.language : "");
    char *yaml = pn_ace_lm_cot_yaml(&s.plan);
    snprintf(out->plan_yaml, sizeof(out->plan_yaml), "%s", yaml ? yaml : "");
    free(yaml);
    out->plan_s = c.plan, out->encode_s = c.encode, out->diffuse_s = c.diffuse, out->decode_s = c.decode;
    pn_acestep_song_free(&s);
    const double audio = out->rate > 0 ? (double)out->n_frames / out->rate : 0;
    if (audio > 0) {
        e->rtf_last = (now_s() - t0) / audio;
        e->rtf[e->n_rtf++ % RTF_KEEP] = e->rtf_last;
        e->audio_total += audio;
    }
    return PN_MUSIC_GEN_OK;
}

void pn_music_result_free(pn_music_result *r)
{
    if (!r)
        return;
    free(r->pcm);
    memset(r, 0, sizeof(*r));
}
