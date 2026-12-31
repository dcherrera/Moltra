/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   lib_api.c
 * @brief  The embedding API of moltra.h: pn_open (options, progress, cancel, error text), pn_model_caps,
 *         pn_model_status_get, and the shared, counted CPU thread pool (engine_pool.h).
 *
 * @status Done.
 * @issues Dense-model loaders report progress per layer; a cancel stops them at the end of the load (the
 *         weights read so far are freed with the model) rather than mid-way.
 * @todo   None
 */
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../../include/moltra.h"
#include "../models/acestep_engine.h"
#include "engine.h"
#include "engine_pool.h"
#include "load_progress.h"
#include "pn_log.h"
#include "qweight.h"
#include "../models/qwen3_asr_ops_metal.h"
#include "../models/rife.h"
#include "../models/rife_model.h"
#ifdef USE_THREADS
#include "threadpool/threadpool.h"
#endif

static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_pool_users;
static int g_pool_threads;
#ifdef USE_THREADS
static struct fw_pool *g_pool;
#endif

void pn_engine_pool_threads(int threads)
{
    pthread_mutex_lock(&g_pool_lock);
    g_pool_threads = threads > 0 ? threads : 0;
    pthread_mutex_unlock(&g_pool_lock);
}

int pn_engine_pool_users(void)
{
    pthread_mutex_lock(&g_pool_lock);
    int n = g_pool_users;
    pthread_mutex_unlock(&g_pool_lock);
    return n;
}

struct fw_pool *pn_engine_pool_acquire(void)
{
#ifdef USE_THREADS
    pthread_mutex_lock(&g_pool_lock);
    if (!g_pool) {
        const char *nt = getenv("PN_THREADS");
        g_pool = fw_pool_new(g_pool_threads ? g_pool_threads : nt ? atoi(nt) : 0);
        if (g_pool) {
            pn_qmv_set_pool(g_pool);
            pn_logf("engine: thread pool created");
        }
    }
    g_pool_users += g_pool != NULL;
    struct fw_pool *p = g_pool;
    pthread_mutex_unlock(&g_pool_lock);
    return p;
#else
    return NULL;
#endif
}

void pn_engine_pool_release(struct fw_pool *pool)
{
#ifdef USE_THREADS
    pthread_mutex_lock(&g_pool_lock);
    if (pool && pool == g_pool && --g_pool_users == 0) {
        pn_qmv_set_pool(NULL);
        fw_pool_free(g_pool);
        g_pool = NULL;
    }
    pthread_mutex_unlock(&g_pool_lock);
#else
    (void)pool;
#endif
}

typedef struct {
    const pn_open_opts *o;
} open_ctx;

static int cancel_requested(const pn_open_opts *o)
{
    return o && o->cancel && *o->cancel;
}

static void report(const pn_open_opts *o, double fraction, const char *stage)
{
    if (o && o->progress)
        o->progress(fraction, stage, o->user);
}

static void layer_hook(int layer, int n_layers, void *user)
{
    open_ctx *c = user;
    if (n_layers > 0)
        report(c->o, 0.05 + 0.9 * (double)layer / (double)n_layers, "layers");
}

static int cpu_profile(const char *profile)
{
    return profile && (strncmp(profile, "mac-", 4) == 0 || strcmp(profile, "cpu") == 0 ||
                       strncmp(profile, "cpu-", 4) == 0);
}

/* "cpu-q8", "k80-q8": matrices to Q8_0 at load. A Mac q8 profile is not offered (refused in pn_open). */
static int q8_profile(const char *profile)
{
    size_t n = profile ? strlen(profile) : 0;
    return n >= 3 && strcmp(profile + n - 3, "-q8") == 0;
}

pn_model *pn_open(const char *path, const pn_open_opts *o, char *err, size_t err_cap)
{
    struct stat st;
    open_ctx ctx = { o };
    if (err && err_cap)
        err[0] = 0;
    pn_log_clear();
    if (!path || stat(path, &st) != 0) {
        snprintf(err, err_cap, "cannot open %s: %s", path ? path : "(null)", path ? strerror(errno) : "no path");
        return NULL;
    }
    if (o && o->profile && strncmp(o->profile, "mac-", 4) == 0 && q8_profile(o->profile)) {
        snprintf(err, err_cap, "profile %s is not offered: Q8_0 is slower and larger than mac-bf16 on the Mac CPU",
                 o->profile);
        return NULL;
    }
    if (cancel_requested(o)) {
        snprintf(err, err_cap, "load cancelled");
        return NULL;
    }
    if (o && o->threads > 0)
        pn_engine_pool_threads(o->threads);
    report(o, 0.0, "open");
    pn_load_opts lo;
    memset(&lo, 0, sizeof(lo));
    lo.cpu_only = o && cpu_profile(o->profile);
    lo.metal = o && o->profile && strncmp(o->profile, "mac-metal-", 10) == 0;
    lo.q8_weights = o && q8_profile(o->profile);
    lo.ctx_cap = o && o->ctx_cap > 0 ? o->ctx_cap : 0;
    pn_load_progress_hook(layer_hook, &ctx);
    pn_model *m = pn_load_ex(path, lo.cpu_only || lo.metal || lo.q8_weights || lo.ctx_cap ? &lo : NULL);
    pn_load_progress_hook(NULL, NULL);
    if (m && cancel_requested(o)) {
        pn_model_free(m);
        snprintf(err, err_cap, "load cancelled");
        return NULL;
    }
    if (!m) {
        snprintf(err, err_cap, "%s", pn_log_last()[0] ? pn_log_last() : "load failed");
        return NULL;
    }
    if (o && o->profile)
        snprintf(m->profile, sizeof(m->profile), "%s", o->profile);
    report(o, 1.0, "ready");
    return m;
}

unsigned pn_model_caps(const pn_model *model)
{
    if (!model)
        return 0;
    if (model->config.arch == PN_ARCH_KOKORO || model->tts)
        return PN_CAP_SPEECH;
    if (model->config.arch == PN_ARCH_ACESTEP)
        return PN_CAP_MUSIC;
    if (model->config.arch == PN_ARCH_RIFE)
        return PN_CAP_INTERPOLATE;
    if (model->config.arch == PN_ARCH_ZIMAGE)
        return PN_CAP_IMAGE;
    if (model->asr)
        return PN_CAP_TRANSCRIBE;
    return pn_embed_dim(model) > 0 ? PN_CAP_EMBED : PN_CAP_CHAT;
}

static const char *arch_name(pn_arch arch)
{
    static const char *const names[] = {
        [PN_ARCH_LLAMA] = "llama",         [PN_ARCH_QWEN2] = "qwen2",       [PN_ARCH_PHI] = "phi",
        [PN_ARCH_MISTRAL] = "mistral",     [PN_ARCH_MIXTRAL] = "mixtral",   [PN_ARCH_RWKVX] = "rwkvx",
        [PN_ARCH_QWEN35MOE] = "qwen35moe", [PN_ARCH_QWEN3] = "qwen3",       [PN_ARCH_BONSAI] = "bonsai",
        [PN_ARCH_QWEN4EXP] = "qwen4exp",   [PN_ARCH_INKLING2] = "inkling2", [PN_ARCH_QWEN3_ASR] = "qwen3asr",
        [PN_ARCH_KOKORO] = "kokoro",       [PN_ARCH_ZIMAGE] = "zimage",     [PN_ARCH_RIFE] = "rife",
        [PN_ARCH_QWEN3_TTS] = "qwen3tts",
    };
    /* One name per architecture: a pn_arch appended without its name here fails the build. */
    _Static_assert(sizeof(names) / sizeof(names[0]) == PN_ARCH_UNKNOWN, "arch_name: a pn_arch has no name");
    return (int)arch >= 0 && (size_t)arch < sizeof(names) / sizeof(names[0]) && names[arch] ? names[arch] : "unknown";
}

int pn_model_status_get(const pn_model *model, pn_model_status *out)
{
    if (!model || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    struct stat st;
    /* ASR and Qwen3-TTS run their decoders as qwen3 */
    out->arch = model->asr ? "qwen3asr" : model->tts ? "qwen3tts" : arch_name(model->config.arch);
    out->profile = model->profile[0] ? model->profile : "default";
    out->backend = pn_model_on_accelerator(model) ? "accelerator" : "cpu";
    out->backend_note = model->backend_note;
    if (model->asr && pn_qwen3_asr_backend(model))
        out->backend = pn_qwen3_asr_backend(model);
    out->weights_bytes = model->path && stat(model->path, &st) == 0 ? (uint64_t)st.st_size : 0;
    out->host_bytes = model->host_admitted;
    pn_model_stats_read(model, &out->rtf_last, &out->rtf_p50, &out->audio_s_total, &out->decode_tok_s);
    if (model->config.arch == PN_ARCH_RIFE && model->weights) {
        out->arch = "rife";
        out->backend = pn_rife_model_ops((pn_rife_model *)model->weights)->name;
        pn_rife_model_stats((pn_rife_model *)model->weights, &out->s_per_frame_last, &out->frames_total, &out->busy);
    }
    if (model->config.arch == PN_ARCH_ACESTEP) {
        out->arch = "acestep";
        out->weights_bytes = pn_acestep_engine_bytes(model);
        pn_acestep_engine_rtf(model, &out->rtf_last, &out->rtf_p50, &out->audio_s_total);
    }
    return 0;
}
