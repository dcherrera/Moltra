/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_decode_budget.c — a batched slot never steps past its context cap, and a
 * failed step is reported as one.
 *
 * The defect: the bind budget was max_tokens - 1 alone, so a seat whose prompt
 * plus reply reached ctx_cap stepped past its KV row; the step failed for every
 * slot in it, and each owner logged finish=stop.
 */

#include "../src/serve/decode_budget.h"
#include "../src/serve/batch_sched.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static void test_budget(void)
{
    printf("budget:\n");
    CHECK(sg_decode_budget(512, 65536, 1000) == 511, "room to spare: max_tokens - 1");
    CHECK(sg_decode_budget(512, 65536, 65200) == 336, "near the cap: cut to ctx_cap - pos");
    CHECK(sg_decode_budget(512, 65536, 65536) == 0, "prompt at the cap: no steps");
    CHECK(sg_decode_budget(512, 65536, 65600) == 0, "never negative");
    CHECK(sg_decode_budget(512, 0, 1 << 30) == 511, "no cap: max_tokens - 1");
    CHECK(sg_decode_budget(1, 65536, 10) == 0, "max_tokens 1: the prefill's token only");
    /* The last step consumes position pos + budget - 1: inside the row. */
    const int pos = 65000, cap = 65536;
    CHECK(pos + sg_decode_budget(4096, cap, pos) - 1 == cap - 1,
          "last stepped position is the row's last");
}

static void test_step_failed(void)
{
    printf("step_failed:\n");
    static pn_batch_sched sched;
    memset(&sched, 0, sizeof sched);
    pthread_mutex_init(&sched.mu, NULL);
    sched.cap = 2;
    CHECK(!bs_slot_step_failed(&sched, 0), "a clean slot did not fail");
    sched.slots[1].step_error = true;
    CHECK(bs_slot_step_failed(&sched, 1), "an errored step is a failure");
    sched.shutdown = true;
    CHECK(!bs_slot_step_failed(&sched, 1), "a shutdown is not a failed step");
    CHECK(!bs_slot_step_failed(&sched, 5) && !bs_slot_step_failed(NULL, 0),
          "bad slot / no scheduler: false");
}

int main(void)
{
    printf("test_decode_budget\n");
    test_budget();
    test_step_failed();
    if (g_failed) {
        fprintf(stderr, "test_decode_budget: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_decode_budget: all passed\n");
    return 0;
}
