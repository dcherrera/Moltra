/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   model_stats.c
 * @brief  See model_stats.h.
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "model_stats.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

void pn_model_note_audio(struct pn_model *model, double wall_s, double audio_s)
{
    if (!model || !(audio_s > 0.0) || !(wall_s >= 0.0))
        return;
    pthread_mutex_lock(&g_lock);
    pn_model_stats *s = &model->stats;
    s->rtf_last = wall_s / audio_s;
    s->rtf[s->next_rtf] = s->rtf_last;
    s->next_rtf = (s->next_rtf + 1) % PN_MODEL_STATS_RTF;
    if (s->n_rtf < PN_MODEL_STATS_RTF)
        s->n_rtf++;
    s->audio_s_total += audio_s;
    pthread_mutex_unlock(&g_lock);
}

void pn_model_note_decode(struct pn_model *model, int tokens, double decode_s)
{
    if (!model || tokens <= 0 || !(decode_s > 0.0))
        return;
    pthread_mutex_lock(&g_lock);
    model->stats.decode_tok_s = (double)tokens / decode_s;
    pthread_mutex_unlock(&g_lock);
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

void pn_model_stats_read(const struct pn_model *model, double *rtf_last, double *rtf_p50, double *audio_s_total,
                         double *decode_tok_s)
{
    double v[PN_MODEL_STATS_RTF];
    pthread_mutex_lock(&g_lock);
    const pn_model_stats *s = &model->stats;
    int n = s->n_rtf;
    memcpy(v, s->rtf, sizeof(v));
    *rtf_last = s->rtf_last;
    *audio_s_total = s->audio_s_total;
    *decode_tok_s = s->decode_tok_s;
    pthread_mutex_unlock(&g_lock);
    qsort(v, (size_t)n, sizeof(v[0]), by_value);
    *rtf_p50 = n == 0 ? 0.0 : n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
