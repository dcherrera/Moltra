/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_mix_model.c
 * @brief  The card stream's depth-mix model (ft_ikr_mix_x) built under the oracle archive's strict FP flags.
 * @status New 2026-12-30.
 * @issues None
 * @todo   None
 */
#include "inkling2_mix_model.h"

#include "tt/tests/ft_tt_ikres_model.h"

void pn_ik_mix_model(const float *const *rows, int nr, const float *q, int nq, int E, const float *gamma, float eps,
                     unsigned x, float *out) {
    ft_ikr_mix_x(rows, nr, q, nq, E, gamma, eps, x, out);
}
