/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_bs_retire_waits_step.c — releasing a slot never races a driver step.
 *
 * The defect (Pantheon Local crashed twice, 11-28 and 11-30, SIGSEGV right after
 * a short session turn whose client had gone): the owner finalizes, then
 * bs_slot_release_stats frees the slot's ring / recent / mtp state under mu and
 * the owner frees the request's grammar hook — while the driver, which got the
 * GPU turn back after finalize, is already inside the next step on that slot
 * (an MTP cycle draws from the grammar and writes the ring on the host AFTER the
 * forward, outside mu). Use after free.
 *
 * Hand-built scheduler (no driver thread, no GPU): a fake step holds the turn,
 * reads the slot's ring at its end, and clears an in-step flag. The owner retires
 * the slot while the step runs. bs_slot_retire must return only after the step
 * ended, with the ring still intact for the step, and must leave the slot IDLE.
 */

#include "../src/serve/batch_sched.h"
#include "../src/core/engine.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

#define STEP_US 120000

static pn_batch_sched g_sched;
static volatile int g_in_step;
static volatile int g_ring_alive_at_step_end;

static void sched_reset(void)
{
    memset(&g_sched, 0, sizeof g_sched);
    pthread_mutex_init(&g_sched.mu, NULL);
    pthread_cond_init(&g_sched.cv_gpu, NULL);
    pthread_cond_init(&g_sched.cv_work, NULL);
    pthread_cond_init(&g_sched.cv_idle, NULL);
    g_sched.cap = 1;
    bs_slot *sl = &g_sched.slots[0];
    sl->slot_idx = 0;
    sl->gpu_idx = 0;
    pthread_cond_init(&sl->cv, NULL);
    sl->status = BS_SLOT_DECODE;
    sl->ring = calloc(16, sizeof(uint32_t));
    sl->ring_cap = 16;
    sl->recent = calloc(16, sizeof(uint32_t));
    sl->max_recent = 16;
    g_in_step = 0;
    g_ring_alive_at_step_end = -1;
}

/* One driver step on the slot: holds the turn, touches the ring at its end. */
static void *step_thread(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&g_sched.mu);
    uint64_t my = g_sched.gpu_ticket_next++;
    while (g_sched.gpu_ticket_serving != my)
        pthread_cond_wait(&g_sched.cv_gpu, &g_sched.mu);
    g_in_step = 1;
    pthread_mutex_unlock(&g_sched.mu);

    usleep(STEP_US);
    g_ring_alive_at_step_end = g_sched.slots[0].ring != NULL;

    pthread_mutex_lock(&g_sched.mu);
    g_in_step = 0;
    g_sched.gpu_ticket_serving++;
    pthread_cond_broadcast(&g_sched.cv_gpu);
    pthread_mutex_unlock(&g_sched.mu);
    return NULL;
}

static void test_retire_waits_for_running_step(void)
{
    printf("retire_waits_for_running_step:\n");
    sched_reset();
    pthread_t st;
    pthread_create(&st, NULL, step_thread, NULL);
    while (!g_in_step)
        usleep(1000);

    bs_request_stats rs;
    bs_slot_retire(&g_sched, 0, &rs);
    int in_step_at_return = g_in_step;
    pthread_join(st, NULL);

    CHECK(in_step_at_return == 0, "retire returned only after the running step ended");
    CHECK(g_ring_alive_at_step_end == 1, "the step still had its ring when it finished");
    CHECK(g_sched.slots[0].status == BS_SLOT_IDLE, "the slot is IDLE after retire");
    CHECK(g_sched.slots[0].ring == NULL, "the ring is freed by retire");
    CHECK(g_sched.gpu_ticket_serving == g_sched.gpu_ticket_next, "turnstile drained");
}

static void test_retire_without_step_is_prompt(void)
{
    printf("retire_without_step_is_prompt:\n");
    sched_reset();
    bs_slot_retire(&g_sched, 0, NULL);
    CHECK(g_sched.slots[0].status == BS_SLOT_IDLE, "an unstepped slot retires");
    CHECK(g_sched.gpu_ticket_serving == g_sched.gpu_ticket_next, "turnstile drained");
}

int main(void)
{
    test_retire_waits_for_running_step();
    test_retire_without_step_is_prompt();
    if (g_failed) {
        fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    printf("all ok\n");
    return 0;
}
