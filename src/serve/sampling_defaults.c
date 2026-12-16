/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   sampling_defaults.c
 * @brief  Implementation of per-model sampling defaults (see sampling_defaults.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "sampling_defaults.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Read one numeric field; returns true and writes *out when it is a number. */
static bool read_number_field(const jr_value *obj, const char *key, double *out)
{
    const jr_value *v = jr_object_get(obj, key);

    if (jr_kind(v) != JR_NUMBER)
        return false;
    *out = jr_as_number(v, 0.0);
    return true;
}

void pn_model_sampling_from_json(const jr_value *obj, pn_model_sampling *out)
{
    double v = 0.0;

    memset(out, 0, sizeof(*out));
    if (!obj || jr_kind(obj) != JR_OBJECT)
        return;
    if ((out->has_temperature = read_number_field(obj, "temperature", &v)))
        out->temperature = (float)v;
    if ((out->has_top_p = read_number_field(obj, "top_p", &v)))
        out->top_p = (float)v;
    if ((out->has_top_k = read_number_field(obj, "top_k", &v)))
        out->top_k = (int)v;
    if ((out->has_min_p = read_number_field(obj, "min_p", &v)))
        out->min_p = (float)v;
    if ((out->has_presence_penalty = read_number_field(obj, "presence_penalty", &v)))
        out->presence_penalty = (float)v;
}

/* One rule per sampling field, shared by the defaults validator and the
 * per-request validator so the two can never disagree. lo/hi are inclusive
 * unless lo_open; `integer` refuses a fractional value. */
typedef struct {
    const char *name;
    double      lo, hi;
    bool        lo_open;
    bool        integer;
    const char *range;   /* as it reads in an error message */
} sampling_rule;

#define SEED_LIMIT 9007199254740992.0   /* 2^53: the integers a JSON double holds exactly */

static const sampling_rule RULE_TEMPERATURE = { "temperature", 0.0, 5.0, false, false, "[0,5]" };
static const sampling_rule RULE_TOP_P       = { "top_p", 0.0, 1.0, true, false, "(0,1]" };
static const sampling_rule RULE_TOP_K       = { "top_k", 0.0, 1000.0, false, true, "[0,1000]" };
static const sampling_rule RULE_MIN_P       = { "min_p", 0.0, 0.0, false, false, NULL };
static const sampling_rule RULE_PRESENCE    = { "presence_penalty", -2.0, 2.0, false, false, "[-2,2]" };
static const sampling_rule RULE_FREQUENCY   = { "frequency_penalty", -2.0, 2.0, false, false, "[-2,2]" };
static const sampling_rule RULE_SEED        = { "seed", -SEED_LIMIT, SEED_LIMIT, false, true,
                                                "[-2^53,2^53]" };
static const sampling_rule RULE_MAX_TOKENS  = { "max_tokens", 1.0, 1048576.0, false, true,
                                                "[1,1048576]" };
static const sampling_rule RULE_MAX_COMPLETION = { "max_completion_tokens", 1.0, 1048576.0, false,
                                                   true, "[1,1048576]" };

/* Write the reason `v` breaks `r` into err and return -1, or return 0. */
static int rule_check(const sampling_rule *r, double v, char *err, size_t errlen)
{
    bool ok = (r->lo_open ? v > r->lo : v >= r->lo) && v <= r->hi;

    if (ok && r->integer && v != (double)(int64_t)v)
        ok = false;
    if (ok)
        return 0;
    if (!r->range)
        snprintf(err, errlen, "%s is not supported by this sampler (only 0 is accepted)", r->name);
    else
        snprintf(err, errlen, "%s must be %s in %s", r->name,
                 r->integer ? "an integer" : "a number", r->range);
    return -1;
}

int pn_model_sampling_validate(const pn_model_sampling *d, char *err, size_t errlen)
{
    if (d->has_temperature && rule_check(&RULE_TEMPERATURE, d->temperature, err, errlen))
        return -1;
    if (d->has_top_p && rule_check(&RULE_TOP_P, d->top_p, err, errlen))
        return -1;
    if (d->has_top_k && rule_check(&RULE_TOP_K, d->top_k, err, errlen))
        return -1;
    if (d->has_min_p && rule_check(&RULE_MIN_P, d->min_p, err, errlen))
        return -1;
    if (d->has_presence_penalty && rule_check(&RULE_PRESENCE, d->presence_penalty, err, errlen))
        return -1;
    return 0;
}

int pn_request_sampling_validate(const jr_value *obj, const char **param, char *err,
                                 size_t errlen)
{
    static const sampling_rule *const rules[] = {
        &RULE_TEMPERATURE, &RULE_TOP_P, &RULE_TOP_K, &RULE_MIN_P, &RULE_PRESENCE,
        &RULE_FREQUENCY, &RULE_SEED, &RULE_MAX_TOKENS, &RULE_MAX_COMPLETION,
    };

    *param = NULL;
    for (size_t i = 0; i < sizeof(rules) / sizeof(rules[0]); i++) {
        const sampling_rule *r = rules[i];
        const jr_value *v = jr_object_get(obj, r->name);
        jr_type kind = jr_kind(v);

        if (kind == JR_NULL)
            continue;
        if (kind != JR_NUMBER) {
            *param = r->name;
            snprintf(err, errlen, "%s must be a number", r->name);
            return -1;
        }
        if (rule_check(r, jr_as_number(v, 0.0), err, errlen) == 0)
            continue;
        *param = r->name;
        return -1;
    }
    return 0;
}

void pn_model_sampling_apply(const pn_model_sampling *request,
                       const pn_model_sampling *model, sg_gen_params *gen)
{
    static const pn_model_sampling none = {0};
    const pn_model_sampling *m = model ? model : &none;
    float pp = 0.0f;

    gen->temperature = request->has_temperature ? request->temperature
                     : m->has_temperature       ? m->temperature
                                                : PN_SAMPLING_FALLBACK_TEMPERATURE;
    gen->top_p = request->has_top_p ? request->top_p
               : m->has_top_p       ? m->top_p
                                    : PN_SAMPLING_FALLBACK_TOP_P;
    gen->top_k = request->has_top_k ? request->top_k
               : m->has_top_k       ? m->top_k
                                    : PN_SAMPLING_FALLBACK_TOP_K;
    pp = request->has_presence_penalty ? request->presence_penalty
       : m->has_presence_penalty       ? m->presence_penalty
                                       : 0.0f;
    gen->presence_penalty = pp < -2.0f ? -2.0f : pp > 2.0f ? 2.0f : pp;
}
