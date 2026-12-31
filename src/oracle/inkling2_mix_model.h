/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_mix_model.h
 * @brief  The card stream's depth-mix model (foundry tt/tests/ft_tt_ikres_model.h ft_ikr_mix_x) compiled with the
 *         oracle archive's strict FP flags (no -ffast-math, no contraction), so its IEEE order is the card's on
 *         every compiler: under gcc's -ffast-math -march=native two inlined copies of the header round differently.
 * @status New 2026-12-30.
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_ORACLE_INKLING2_MIX_MODEL_H
#define PANTHEON_ORACLE_INKLING2_MIX_MODEL_H

/** ft_ikr_mix_x(rows, nr, q, nq, E, gamma, eps, x, out): `nq` mixes of the `nr` rows (oldest block first, then cur)
 *  under queries q [nq][E], each normed by gamma when non-NULL; `x` the FT_IKR_X_* points carried in fp32. */
void pn_ik_mix_model(const float *const *rows, int nr, const float *q, int nq, int E, const float *gamma, float eps,
                     unsigned x, float *out);

#endif /* PANTHEON_ORACLE_INKLING2_MIX_MODEL_H */
