/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_mtp_tool_defaults.c
 * @brief MTP on tool turns ships default on: PN_MTP_GRAMMAR, QWEN35_SHORT_ROW_VERIFY and
 *        QWEN35_SPEC_REFIT are on when unset and off with "0" (the first two through the shared
 *        parse, the third through pn_spec_depth_init).
 *
 * @status complete
 * @issues None
 * @todo None
 */
#include "../src/core/spec_depth.h"
#include "../src/models/qwen35moe_pcie_stage.h"

#include <stdio.h>
#include <stdlib.h>

static int g_fail;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            printf("FAIL %s (%s:%d)\n", msg, __FILE__, __LINE__);           \
            g_fail++;                                                       \
        }                                                                   \
    } while (0)

static int refit_with(const char *v)
{
    pn_spec_depth c;

    if (v)
        setenv("QWEN35_SPEC_REFIT", v, 1);
    else
        unsetenv("QWEN35_SPEC_REFIT");
    pn_spec_depth_init(&c, 4);
    unsetenv("QWEN35_SPEC_REFIT");
    return c.refit;
}

int main(void)
{
    /* PN_MTP_GRAMMAR (batch_sched_spec.c) and QWEN35_SHORT_ROW_VERIFY (qwen35moe_forward_cuda.c)
     * are CUDA-only statics read once per process; both parse with this. */
    CHECK(qw_env_flag_default_on(NULL) && qw_env_flag_default_on("") && qw_env_flag_default_on("1"),
          "unset is on");
    CHECK(!qw_env_flag_default_on("0"), "=0 is off");
    CHECK(refit_with(NULL) && refit_with("1"), "QWEN35_SPEC_REFIT: unset is on");
    CHECK(!refit_with("0"), "QWEN35_SPEC_REFIT=0 is off");

    printf(g_fail ? "test_mtp_tool_defaults: %d FAILED\n" : "test_mtp_tool_defaults: all passed%.0d\n",
           g_fail);
    return g_fail ? 1 : 0;
}
