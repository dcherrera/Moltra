/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_spec_draft_aim.c
 * @brief Gate for aimed MTP drafts (spec_draft_aim.h): each draft is the token the plain sampler
 *        ranks first after the repeat penalty over that draft's window.
 *
 * @status Complete. CPU-only — no card, no model.
 * @issues None
 * @todo None
 *
 * Hand cases: no window hit (the raw argmax), a hit that demotes the top pair below the runner-up,
 * a negative value made more negative, a draft's window holding the earlier drafts, the window
 * sliding past max_recent, ties to the lower id, pairs past the vocabulary, the `moved` count,
 * and when aiming applies. Then random rows at the served sampling (1.0 / 20 / 0.95, repeat
 * 1.1 over 64) and two other settings: the aimed draft == the argmax of
 * pn_sampler_row_final_probs on the same 8 pairs and window (rows -inf outside the pairs, so the
 * penalty cannot lift a token from outside them), for draft 0 and for a draft 3 deep.
 * Red (by hand): drop the penalty line in pn_spec_aimed_draft; the demote, negative, window and
 * random cases must fail.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/engine.h"
#include "../src/core/spec_draft_aim.h"

#define NV 512
#define PAIRS 8
#define ROWS 4000

static int g_fail;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        g_fail++;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t xr(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)g_rng; }
static float xf(void) { return (float)(xr() & 0xFFFFFF) / 16777216.0f; }

static pn_sampling_params served(void)
{
    pn_sampling_params p = pn_sampling_defaults();

    p.temperature = 1.0f;
    p.top_p = 0.95f;
    p.top_k = 20;
    return p;
}

static uint32_t aim1(pn_spec_draft_aim *a, int i, const uint32_t *ids, const float *v, uint32_t n)
{
    return pn_spec_aimed_draft(a, i, ids, v, n);
}

static void hand_cases(void)
{
    pn_sampling_params p = served();
    pn_spec_draft_aim a;
    const uint32_t win[] = { 40, 41, 7 };
    const uint32_t ids[] = { 7, 9, 3 };
    const float v[] = { 10.0f, 9.5f, 1.0f };

    memset(&a, 0, sizeof(a));
    pn_spec_aim_begin(&a, &p, win, 2, 64, NV);   /* window 40, 41: no hit */
    check(aim1(&a, 0, ids, v, 3) == 7u, "no window hit: the raw argmax");
    pn_spec_aim_begin(&a, &p, win, 3, 64, NV);   /* 7 in the window: 10 / 1.1 = 9.09 < 9.5 */
    check(aim1(&a, 0, ids, v, 3) == 9u, "a hit demotes the top pair below the runner-up");
    check(a.moved == 1u && a.drafted == 2u, "moved counts the demoted draft only");
    {
        const uint32_t nid[] = { 7, 9 };
        const float nv[] = { -1.0f, -1.05f };   /* -1 * 1.1 = -1.1 < -1.05 */
        check(aim1(&a, 0, nid, nv, 2) == 9u, "a negative value is multiplied (more negative)");
    }
    {
        /* Draft 0 = 9 (no hit), so draft 1's window holds 9 and demotes it. */
        const uint32_t i0[] = { 9, 5 }, i1[] = { 9, 5 };
        const float v0[] = { 4.0f, 1.0f }, v1[] = { 4.0f, 3.8f };

        pn_spec_aim_begin(&a, &p, win, 2, 64, NV);
        check(aim1(&a, 0, i0, v0, 2) == 9u && aim1(&a, 1, i1, v1, 2) == 5u,
              "draft 1's window holds draft 0");
    }
    {
        /* max_recent 3, base window 40, 41, 7 and draft 0 = 9: draft 1's window is 41, 7, 9 —
         * 40 has slid out (not demoted), 41 is still in (demoted). */
        const uint32_t i0[] = { 9 }, i1[] = { 40, 41, 2 };
        const float v0[] = { 1.0f }, v1[] = { 5.0f, 5.0f, 4.7f };

        pn_spec_aim_begin(&a, &p, win, 3, 3, NV);
        aim1(&a, 0, i0, v0, 1);
        check(aim1(&a, 1, i1, v1, 3) == 40u, "the window slides at max_recent");
        const uint32_t i2[] = { 41, 2 };
        const float v2[] = { 5.0f, 4.7f };
        check(aim1(&a, 1, i2, v2, 2) == 2u, "a token still in the slid window is demoted");
    }
    {
        const uint32_t ti[] = { 12, 11, 600 };
        const float tv[] = { 2.0f, 2.0f, 9.0f };

        pn_spec_aim_begin(&a, &p, win, 2, 64, NV);
        check(aim1(&a, 0, ti, tv, 3) == 11u, "ties go to the lower id; pairs past the vocabulary skipped");
    }
    {
        pn_sampling_params g = served(), r = served();

        g.temperature = 0.0f;
        r.repeat_penalty = 1.0f;
        check(pn_spec_aim_applies(&p) && !pn_spec_aim_applies(&g) && !pn_spec_aim_applies(&r),
              "applies when sampled with a repeat penalty only");
    }
}

/* Random rows: the aimed draft vs the plain sampler's own first-ranked token on the same pairs. */
static void random_rows(float t, int k, float tp, float rp, int depth, const char *name)
{
    pn_sampling_params p = served();
    float *row = malloc(NV * sizeof(float));
    int r, agree = 0, moved = 0, compared = 0;

    p.temperature = t;
    p.top_k = k;
    p.top_p = tp;
    p.repeat_penalty = rp;
    for (r = 0; r < ROWS; r++) {
        uint32_t win[64], ids[PAIRS], drafts_before[4];
        float v[PAIRS], probs[64];
        int fids[64], n_win = 64, i, j, S, top = 0;
        pn_spec_draft_aim a;

        /* The pairs: 8 distinct ids, a heavy head. */
        for (i = 0; i < PAIRS; i++) {
            uint32_t id;
            do {
                id = xr() % NV;
                for (j = 0; j < i && ids[j] != id; j++) {}
            } while (j < i);
            ids[i] = id;
            v[i] = 12.0f - 1.2f * (float)i + 1.5f * xf() - (xf() < 0.1f ? 14.0f : 0.0f);
        }
        /* A window that often holds the head's top pairs. */
        for (i = 0; i < n_win; i++)
            win[i] = xf() < 0.08f ? ids[xr() % 3] : xr() % NV;
        memset(&a, 0, sizeof(a));
        pn_spec_aim_begin(&a, &p, win, n_win, 64, NV);
        /* Earlier drafts (depth of them) from unrelated pairs: they slide the window. */
        for (i = 0; i < depth; i++) {
            uint32_t di = ids[xr() % PAIRS];
            float dv = 1.0f;

            drafts_before[i] = aim1(&a, i, &di, &dv, 1);
        }
        const uint32_t got = aim1(&a, depth, ids, v, PAIRS);
        /* The plain sampler's view: the sliding window plain decode would have, the same row. */
        uint32_t sw[64];
        int ns = 0;
        for (i = depth; i < n_win; i++) sw[ns++] = win[i];
        for (i = 0; i < depth; i++) sw[ns++] = drafts_before[i];
        for (i = 0; i < NV; i++) row[i] = -INFINITY;
        for (i = 0; i < PAIRS; i++) row[ids[i]] = v[i];
        S = pn_sampler_row_final_probs(row, NV, &p, sw, ns, false, fids, probs, 64);
        if (S < 1)
            continue;
        for (i = 1; i < S; i++)
            if (probs[i] > probs[top]) top = i;
        compared++;
        agree += (uint32_t)fids[top] == got;
        moved += a.moved > 0;
    }
    free(row);
    char what[160];
    snprintf(what, sizeof(what), "%s, draft %d: aimed == sampler's first-ranked in %d of %d rows "
             "(%d moved off the raw argmax)", name, depth, agree, compared, moved);
    check(compared > ROWS / 2 && agree == compared && moved > compared / 50, what);
}

int main(void)
{
    printf("test_spec_draft_aim\n");
    hand_cases();
    random_rows(1.0f, 20, 0.95f, 1.1f, 0, "served 1.0/20/0.95 rp 1.1");
    random_rows(1.0f, 20, 0.95f, 1.1f, 3, "served 1.0/20/0.95 rp 1.1");
    random_rows(0.6f, 20, 0.95f, 1.1f, 2, "0.6/20/0.95 rp 1.1");
    random_rows(0.8f, 40, 0.90f, 1.3f, 1, "0.8/40/0.9 rp 1.3");
    printf("%s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
