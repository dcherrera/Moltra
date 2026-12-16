/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_libm.h
 * @brief  glibc's float libm on x86-64 without FMA, bit for bit, on any IEEE host.
 *
 * llama.cpp's CPU backend calls expf / sinf / cosf / powf / log1pf from libm. The oracle
 * box runs glibc (generic C paths: no FMA ifunc on a CPU without FMA), so these ports
 * reproduce its results exactly. Built without -ffast-math and with -ffp-contract=off
 * (the oracle archive in the Makefile): a fused multiply-add changes the bits.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_ORACLE_LIBM_H
#define PANTHEON_ORACLE_LIBM_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * glibc expf (Arm optimized-routines, 32-entry exp2 table, double evaluation).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_expf(float x);

/** glibc sinf (Arm optimized-routines). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_sinf(float x);

/** glibc cosf (Arm optimized-routines). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_cosf(float x);

/** glibc powf (Arm optimized-routines). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_powf(float x, float y);

/**
 * glibc log1pf (CORE-MATH, correctly rounded).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_log1pf(float x);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_ORACLE_LIBM_H */
