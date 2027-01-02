/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_inkling_defaults.c
 * @brief Inkling 2's card defaults (pn_ik_tt_env_defaults, pn_ik_tt_moe_bridge_on), no card:
 *   - unset: the MoE's completion pull (PN_TT_MOE_PULL=1), the pull on every split
 *     (PN_TT_GROUP_PULL=2), streaming reads, 84 register windows and the experts over 3 DRAM banks
 *     (PN_TT_MOE_EXPERT_BANKS=3), the attention over 24 members (PN_IK_TT_ATTN_SPLIT=3), one TLB window a
 *     core (FT_TT_UDRV_ONE_BANK=1), the experts' row-0 A reads (PN_TT_MOE_A_ROW0=1) and 72 expert members
 *     (PN_TT_MOE_CORE_LIST, 72 distinct cores clear of ikattn's), the row-0 tanh gates (PN_TT_GATE_ROW0=1) and the
 *     mixes over 4 ikres cores (PN_IK_TT_MIX_CORES=4, the siblings' 82-84 none of the experts') and the
 *     attention descriptor's fixed-cost flags (PN_IK_TT_ATTN_LIVE / _BATCH / _ONCE=1) and its pre-ops by role
 *     (PN_IK_TT_ATTN_ROLES=1), ikres's constants resident and NoC gather (PN_IK_TT_CONST_RESIDENT / _GATHER_NOC=1)
 *     are set; the bridge arms with
 *     the card scale;
 *   - an operator's own value wins (=0 stays 0);
 *   - PN_IK_TT_MOE_BRIDGE=0, or no card scale: no bridge.
 * Needs USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_TT

#include "../src/models/inkling2_tt.h"

static int g_checks, g_failures;

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

static bool env_is(const char *name, const char *want)
{
    const char *v = getenv(name);

    return v && strcmp(v, want) == 0;
}

static const char *const k_vars[] = { "PN_TT_MOE_PULL", "PN_TT_GROUP_PULL", "FT_TT_STREAM_READS",
                                      "FT_TT_UDRV_REGISTER_WINDOWS", "PN_IK_TT_MOE_BRIDGE",
                                      "PN_TT_MOE_EXPERT_BANKS", "PN_IK_TT_ATTN_SPLIT", "FT_TT_UDRV_ONE_BANK",
                                      "PN_TT_MOE_A_ROW0", "PN_TT_MOE_CORE_LIST", "PN_IK_TT_REPLAY",
                                      "PN_TT_PULLER_CORE", "PN_TT_GATE_ROW0", "PN_IK_TT_MIX_CORES",
                                      "PN_IK_TT_ATTN_LIVE", "PN_IK_TT_ATTN_BATCH", "PN_IK_TT_ATTN_ONCE",
                                      "PN_IK_TT_ATTN_ROLES", "PN_IK_TT_CONST_RESIDENT", "PN_IK_TT_GATHER_NOC" };

/** `list` names 72 distinct cores below 140, none of ikattn's (50-57, 120-135). */
static bool moe_cores_ok(const char *list)
{
    bool seen[140] = { false };
    unsigned n = 0;
    char *end;

    for (const char *at = list; at && *at; at = *end == ',' ? end + 1 : end) {
        const unsigned long core = strtoul(at, &end, 10);

        if (end == at || core >= 140u || seen[core] || (core >= 50u && core <= 57u) || (core >= 120u && core <= 135u))
            return false;
        seen[core] = true;
        n++;
    }
    return n == 72u;
}

static bool core_in_list(const char *list, unsigned long want)
{
    char *end;

    for (const char *at = list; at && *at; at = *end == ',' ? end + 1 : end) {
        const unsigned long core = strtoul(at, &end, 10);

        if (end == at)
            return false;
        if (core == want)
            return true;
    }
    return false;
}
static void clear_vars(void)
{
    for (size_t i = 0; i < sizeof(k_vars) / sizeof(k_vars[0]); i++)
        unsetenv(k_vars[i]);
}

static void test_unset(void)
{
    clear_vars();
    pn_ik_tt_env_defaults();
    check(env_is("PN_TT_MOE_PULL", "1"), "unset: the MoE pull on");
    check(env_is("PN_TT_GROUP_PULL", "2"), "unset: the pull on every split");
    check(env_is("FT_TT_STREAM_READS", "1"), "unset: streaming reads on");
    check(env_is("FT_TT_UDRV_REGISTER_WINDOWS", "84"), "unset: 84 register windows");
    check(env_is("PN_TT_MOE_EXPERT_BANKS", "3"), "unset: the experts over 3 banks");
    check(env_is("PN_IK_TT_ATTN_SPLIT", "3"), "unset: the attention over 3 members a group");
    check(env_is("FT_TT_UDRV_ONE_BANK", "1"), "unset: one TLB window a core");
    check(env_is("PN_TT_MOE_A_ROW0", "1"), "unset: the experts read A's row 0 only");
    check(moe_cores_ok(getenv("PN_TT_MOE_CORE_LIST")), "unset: 72 expert cores, none of ikattn's");
    check(env_is("PN_IK_TT_REPLAY", "2"), "unset: each token one streamed segment set");
    check(env_is("PN_TT_PULLER_CORE", "92") && !core_in_list(getenv("PN_TT_MOE_CORE_LIST"), 92u),
          "unset: the puller on core 92, none of the experts'");
    check(env_is("PN_TT_GATE_ROW0", "1"), "unset: the tanh gates on row 0 only");
    check(env_is("PN_IK_TT_MIX_CORES", "4") && !core_in_list(getenv("PN_TT_MOE_CORE_LIST"), 82u) &&
              !core_in_list(getenv("PN_TT_MOE_CORE_LIST"), 83u) && !core_in_list(getenv("PN_TT_MOE_CORE_LIST"), 84u),
          "unset: the mixes over 4 ikres cores, the siblings none of the experts'");
    check(env_is("PN_IK_TT_ATTN_LIVE", "1") && env_is("PN_IK_TT_ATTN_BATCH", "1") && env_is("PN_IK_TT_ATTN_ONCE", "1"),
          "unset: the attention's live blocks, batched reads and once-a-residency seed");
    check(env_is("PN_IK_TT_ATTN_ROLES", "1") && env_is("PN_IK_TT_ATTN_SPLIT", "3"),
          "unset: the attention's pre-ops by role, at its split of 3");
    check(env_is("PN_IK_TT_CONST_RESIDENT", "1") && env_is("PN_IK_TT_GATHER_NOC", "1"),
          "unset: ikres's constants resident and its NoC gather");
    check(pn_ik_tt_moe_bridge_on(1) == 1, "unset: the bridge arms with the card scale");
    check(pn_ik_tt_moe_bridge_on(0) == 0, "no card scale: no bridge");
}

static void test_operator_wins(void)
{
    clear_vars();
    setenv("PN_TT_MOE_PULL", "0", 1);
    setenv("PN_TT_GROUP_PULL", "0", 1);
    setenv("FT_TT_STREAM_READS", "0", 1);
    setenv("PN_IK_TT_MOE_BRIDGE", "0", 1);
    setenv("PN_TT_MOE_EXPERT_BANKS", "0", 1);
    setenv("PN_IK_TT_ATTN_SPLIT", "1", 1);
    setenv("FT_TT_UDRV_ONE_BANK", "0", 1);
    setenv("PN_TT_MOE_A_ROW0", "0", 1);
    setenv("PN_TT_MOE_CORE_LIST", "0,1", 1);
    setenv("PN_IK_TT_REPLAY", "0", 1);
    setenv("PN_TT_PULLER_CORE", "89", 1);
    setenv("PN_TT_GATE_ROW0", "0", 1);
    setenv("PN_IK_TT_MIX_CORES", "1", 1);
    setenv("PN_IK_TT_ATTN_LIVE", "0", 1);
    setenv("PN_IK_TT_ATTN_BATCH", "0", 1);
    setenv("PN_IK_TT_ATTN_ONCE", "0", 1);
    setenv("PN_IK_TT_ATTN_ROLES", "0", 1);
    setenv("PN_IK_TT_CONST_RESIDENT", "0", 1);
    setenv("PN_IK_TT_GATHER_NOC", "0", 1);
    pn_ik_tt_env_defaults();
    check(env_is("PN_TT_MOE_PULL", "0"), "PN_TT_MOE_PULL=0 kept");
    check(env_is("PN_TT_GROUP_PULL", "0"), "PN_TT_GROUP_PULL=0 kept");
    check(env_is("FT_TT_STREAM_READS", "0"), "FT_TT_STREAM_READS=0 kept");
    check(env_is("PN_TT_MOE_EXPERT_BANKS", "0"), "PN_TT_MOE_EXPERT_BANKS=0 kept");
    check(env_is("PN_IK_TT_ATTN_SPLIT", "1"), "PN_IK_TT_ATTN_SPLIT=1 kept");
    check(env_is("FT_TT_UDRV_ONE_BANK", "0"), "FT_TT_UDRV_ONE_BANK=0 kept");
    check(env_is("PN_TT_MOE_A_ROW0", "0"), "PN_TT_MOE_A_ROW0=0 kept");
    check(env_is("PN_TT_MOE_CORE_LIST", "0,1"), "PN_TT_MOE_CORE_LIST kept");
    check(env_is("PN_IK_TT_REPLAY", "0"), "PN_IK_TT_REPLAY=0 kept");
    check(env_is("PN_TT_PULLER_CORE", "89"), "PN_TT_PULLER_CORE kept");
    check(env_is("PN_TT_GATE_ROW0", "0"), "PN_TT_GATE_ROW0=0 kept");
    check(env_is("PN_IK_TT_MIX_CORES", "1"), "PN_IK_TT_MIX_CORES=1 kept");
    check(env_is("PN_IK_TT_ATTN_LIVE", "0") && env_is("PN_IK_TT_ATTN_BATCH", "0") && env_is("PN_IK_TT_ATTN_ONCE", "0"),
          "PN_IK_TT_ATTN_LIVE / _BATCH / _ONCE=0 kept");
    check(env_is("PN_IK_TT_ATTN_ROLES", "0"), "PN_IK_TT_ATTN_ROLES=0 kept");
    check(env_is("PN_IK_TT_CONST_RESIDENT", "0") && env_is("PN_IK_TT_GATHER_NOC", "0"),
          "PN_IK_TT_CONST_RESIDENT / _GATHER_NOC=0 kept");
    check(pn_ik_tt_moe_bridge_on(1) == 0, "PN_IK_TT_MOE_BRIDGE=0: no bridge");
    setenv("PN_IK_TT_MOE_BRIDGE", "1", 1);
    check(pn_ik_tt_moe_bridge_on(1) == 1, "PN_IK_TT_MOE_BRIDGE=1: the bridge");
    clear_vars();
}

int main(void)
{
    test_unset();
    test_operator_wins();
    printf("test_tt_inkling_defaults: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else

int main(void)
{
    printf("test_tt_inkling_defaults: skipped (USE_TT=0)\n");
    return 0;
}

#endif
