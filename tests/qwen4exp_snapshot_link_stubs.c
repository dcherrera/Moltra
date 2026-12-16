/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file qwen4exp_snapshot_link_stubs.c
 * @brief Link stubs for host-only tests that compile src/core/prefix_cache.c or
 *        src/core/session_snapshot.c without the engine. Those files reach Qwen4's resident
 *        sequence through qwen4exp_serve.c; these tests never load a Qwen4, so the calls only
 *        need to exist (and refuse). The snapshot container (qwen4exp_snapshot.c) is linked as is.
 *
 * @status Used by test_llama_state_snapshot, test_prefix_cache_sys, the think_history ladder
 *         tests and test_session_watch.
 * @issues None
 * @todo None
 */

#include "../src/models/qwen4exp_serve.h"

void *pn_qwen4exp_state_snapshot(const pn_state *state, int pos, int full)
{
    (void)state; (void)pos; (void)full;
    return NULL;
}

int pn_qwen4exp_state_snapshot_valid(const pn_state *state, const void *snap)
{
    (void)state; (void)snap;
    return 0;
}

int pn_qwen4exp_state_restore(pn_state *state, const void *snap)
{
    (void)state; (void)snap;
    return -1;
}
