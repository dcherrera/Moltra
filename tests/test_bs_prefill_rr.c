/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_bs_prefill_rr.c — several sessions prefilling at once advance in turn
 * (QWEN35_BS_PREFILL_RR_MS, batch_sched_prefill_rr.h), and a short turn takes
 * the turn ahead of long ones (QWEN35_BS_TURN_SHORTEST,
 * batch_sched_turn_order.h).
 *
 * The defects: with nobody decoding, bs_prefill_yield kept the turn whenever
 * only another prefill waited, so seats that filled at the same time
 * prefilled one after another — the last one waited out every other prompt;
 * and a hand-over went to the OLDEST waiter, so a short turn queued behind
 * long prompts waited for all of them.
 *
 * Hand-built scheduler (no driver thread, no GPU): three long prefills (6
 * chunks) and one short turn (1 chunk, queued last — an agent's compaction
 * summary behind three cold prompts) each take the turn with the real
 * bs_prefill_begin and call the real bs_prefill_yield between chunks. The trace
 * of seat ids shows who ran when. Both switches are read once per process,
 * so the Makefile runs this four times:
 *   SHORTEST=0, RR unset  the seats serialize (each seat's chunks are one
 *                         contiguous run, the short turn last): before the fix;
 *   SHORTEST=0, RR=50     every long seat runs a chunk before any finishes,
 *                         the short turn is through before any long seat
 *                         finishes, a holder keeps the turn for the quantum;
 *   default, RR unset     the short turn runs at the first hand-over, right
 *                         after the holder's first chunk;
 *   default, RR=50        both.
 */

#include "../src/serve/batch_sched.h"
#include "../src/serve/batch_sched_prefill_rr.h"
#include "../src/serve/batch_sched_turn_order.h"
#include "../src/core/engine.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

#define N_SEATS   4
#define N_LONG    3
#define N_CHUNKS  6
#define CHUNK_US  20000
#define CHUNK_TOK 1000      /* tokens a long seat prefills a chunk */
#define SHORT_TOK 474       /* the short turn (a compaction summary) */
#define SHORT     (N_SEATS - 1)
#define N_TRACE   (N_LONG * N_CHUNKS + 1)

static int seat_chunks(int seat) { return seat == SHORT ? 1 : N_CHUNKS; }
static int seat_tokens(int seat) { return seat == SHORT ? SHORT_TOK : N_CHUNKS * CHUNK_TOK; }

static pn_batch_sched g_sched;
static struct pn_state g_states[N_SEATS];

static pthread_mutex_t g_trace_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_trace[N_TRACE];
static double g_trace_ms[N_TRACE];   /* when each chunk finished */
static int g_trace_n;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void trace_chunk(int seat)
{
    pthread_mutex_lock(&g_trace_mu);
    g_trace_ms[g_trace_n] = now_ms();
    g_trace[g_trace_n++] = seat;
    pthread_mutex_unlock(&g_trace_mu);
}

static void sched_reset(void)
{
    memset(&g_sched, 0, sizeof g_sched);
    pthread_mutex_init(&g_sched.mu, NULL);
    pthread_cond_init(&g_sched.cv_gpu, NULL);
    pthread_cond_init(&g_sched.cv_work, NULL);
    pthread_cond_init(&g_sched.cv_idle, NULL);
    g_sched.cap = N_SEATS;
    for (int i = 0; i < N_SEATS; i++) {
        memset(&g_states[i], 0, sizeof g_states[i]);
        g_sched.slots[i].slot_idx = i;
        g_sched.slots[i].gpu_idx = -1;
        g_sched.slots[i].status = BS_SLOT_PREFILL;
        g_sched.slots[i].state = &g_states[i];
        pthread_cond_init(&g_sched.slots[i].cv, NULL);
    }
    g_trace_n = 0;
}

/* Stands in for bs_slot_bind: the turn ends after the last chunk. */
static void return_turn(void)
{
    pthread_mutex_lock(&g_sched.mu);
    g_sched.gpu_ticket_serving++;
    pthread_cond_broadcast(&g_sched.cv_gpu);
    pthread_mutex_unlock(&g_sched.mu);
}

static int prefills_waiting(void)
{
    pthread_mutex_lock(&g_sched.mu);
    int n = g_sched.n_prefill_waiting;
    pthread_mutex_unlock(&g_sched.mu);
    return n;
}

static int turn_waiters(void)
{
    pthread_mutex_lock(&g_sched.mu);
    int n = (int)(g_sched.gpu_ticket_next - g_sched.gpu_ticket_serving) - 1;
    pthread_mutex_unlock(&g_sched.mu);
    return n;
}

static void wait_prefills_waiting(int n)
{
    for (int i = 0; i < 2000 && prefills_waiting() < n; i++)
        usleep(1000);
}

/* One seat's prefill. Seat 0 waits after its first chunk until every other
 * seat is queued, so the first yield sees them all. */
static void *seat_thread(void *arg)
{
    const int seat = (int)(intptr_t)arg;
    const int n = seat_chunks(seat);
    /* What bs_prefill_resume_think advertises while the request waits. */
    pthread_mutex_lock(&g_sched.mu);
    g_sched.slots[seat].pf_wait_est = seat_tokens(seat);
    pthread_mutex_unlock(&g_sched.mu);
    bs_prefill_begin(&g_sched, seat);
    pthread_mutex_lock(&g_sched.mu);
    g_sched.slots[seat].pf_wait_est = 0;
    pthread_mutex_unlock(&g_sched.mu);
    for (int c = 0; c < n; c++) {
        usleep(CHUNK_US);
        trace_chunk(seat);
        if (seat == 0 && c == 0)
            wait_prefills_waiting(N_SEATS - 1);
        if (c < n - 1) {
            bs_prefill_note_left(&g_sched, seat, (n - c - 1) * CHUNK_TOK);
            bs_prefill_yield(&g_sched, seat);
        }
    }
    return_turn();
    return NULL;
}

static void run_three_seats(void)
{
    sched_reset();
    pthread_t th[N_SEATS];
    pthread_create(&th[0], NULL, seat_thread, (void *)(intptr_t)0);
    for (int i = 0; i < 2000 && turn_waiters() < 0; i++)
        usleep(1000);
    for (int s = 1; s < N_SEATS; s++) {
        if (s == SHORT)   /* the short turn queues behind the long ones */
            wait_prefills_waiting(N_LONG - 1);
        pthread_create(&th[s], NULL, seat_thread, (void *)(intptr_t)s);
    }
    for (int s = 0; s < N_SEATS; s++)
        pthread_join(th[s], NULL);
    printf("  trace:");
    for (int i = 0; i < g_trace_n; i++)
        printf(" %d", g_trace[i]);
    printf("\n");
}

static int first_chunk_at(int seat)
{
    for (int i = 0; i < g_trace_n; i++)
        if (g_trace[i] == seat)
            return i;
    return -1;
}

static int last_chunk_at(int seat)
{
    for (int i = g_trace_n - 1; i >= 0; i--)
        if (g_trace[i] == seat)
            return i;
    return -1;
}

/* Times the trace switches seats: N_SEATS - 1 when each seat ran in one go. */
static int seat_switches(void)
{
    int n = 0;
    for (int i = 1; i < g_trace_n; i++)
        n += g_trace[i] != g_trace[i - 1];
    return n;
}

static void test_seats_serialize_when_off(void)
{
    printf("seats_serialize_when_off:\n");
    run_three_seats();
    CHECK(g_trace_n == N_TRACE, "every chunk ran");
    CHECK(seat_switches() == N_SEATS - 1,
          "quantum off: each seat prefills in one run (today's behaviour)");
    CHECK(first_chunk_at(SHORT) == N_TRACE - 1,
          "quantum off: the short turn waits out every long prefill");
}

/* Length of the run of chunks starting at trace index i. */
static int run_at(int i)
{
    int n = 0;
    while (i + n < g_trace_n && g_trace[i + n] == g_trace[i])
        n++;
    return n;
}

static void test_short_goes_first(void)
{
    printf("short_goes_first:\n");
    run_three_seats();
    CHECK(g_trace_n == N_TRACE, "every chunk ran");
    CHECK(g_trace_n > 1 && g_trace[1] == SHORT,
          "the short turn takes the first hand-over, ahead of the long seats queued first");
    CHECK(prefills_waiting() == 0, "no prefill left counted as waiting");
    CHECK(turn_waiters() == -1, "turnstile drained");
}

static void test_seats_advance_together(int quantum_ms, bool shortest)
{
    printf("seats_advance_together (quantum %d ms, shortest %s):\n", quantum_ms,
           shortest ? "on" : "off");
    run_three_seats();
    CHECK(g_trace_n == N_TRACE, "every chunk ran");
    int latest_first = 0, earliest_last = g_trace_n;
    for (int s = 0; s < N_LONG; s++) {
        if (first_chunk_at(s) > latest_first)
            latest_first = first_chunk_at(s);
        if (last_chunk_at(s) < earliest_last)
            earliest_last = last_chunk_at(s);
    }
    CHECK(latest_first < earliest_last,
          "every long seat runs a chunk before any long seat finishes");
    CHECK(first_chunk_at(SHORT) < earliest_last,
          "the short turn is through before any long prefill finishes");
    if (shortest)
        CHECK(g_trace_n > 1 && g_trace[1] == SHORT,
              "the short turn takes the first hand-over");
    /* A run that ends in a hand-over (the seat still has chunks) took the turn
     * right after the previous chunk, so it must span at least the quantum;
     * counted in wall time, not chunks: a slow runner stretches a chunk. The
     * first run is skipped (its turn began before the trace did). */
    int handed = 0, short_held = 0;
    for (int i = 0; i < g_trace_n;) {
        const int seat = g_trace[i];
        const int len = run_at(i);
        const int end = i + len - 1;
        if (i > 0 && seat != SHORT && last_chunk_at(seat) != end) {
            handed++;
            if (g_trace_ms[end] - g_trace_ms[i - 1] < (double)quantum_ms)
                short_held++;
        }
        i += len;
    }
    CHECK(handed > 0 && short_held == 0,
          "a long seat keeps the turn for the quantum, then hands it over");
    CHECK(run_at(first_chunk_at(shortest ? 1 : 0)) < N_CHUNKS,
          "and no seat prefills its whole range in one run");
    CHECK(prefills_waiting() == 0, "no prefill left counted as waiting");
    CHECK(turn_waiters() == -1, "turnstile drained");
}

static void test_alone_keeps_turn(int quantum_ms)
{
    printf("alone_keeps_turn:\n");
    sched_reset();
    bs_prefill_begin(&g_sched, 0);
    usleep((useconds_t)(quantum_ms + 10) * 1000);
    for (int c = 0; c < 3; c++)
        bs_prefill_yield(&g_sched, 0);
    pthread_mutex_lock(&g_sched.mu);
    uint64_t next = g_sched.gpu_ticket_next;
    uint64_t serving = g_sched.gpu_ticket_serving;
    pthread_mutex_unlock(&g_sched.mu);
    CHECK(next == 1 && serving == 0, "past the quantum with nobody waiting: turn kept");
    return_turn();
}

static void test_turn_pick(void)
{
    printf("turn_pick:\n");
    const bs_turn_prefill fifo[] = { { 6000, true }, { 6000, true }, { 474, true } };
    CHECK(bs_turn_pick(fifo, 3, 512) == 2, "a fresh short prefill moves ahead of long ones");
    const bs_turn_prefill tie[] = { { 6000, true }, { 5800, true } };
    CHECK(bs_turn_pick(tie, 2, 512) == 0, "within the margin: FIFO");
    const bs_turn_prefill yielder[] = { { 6000, true }, { 300, false } };
    CHECK(bs_turn_pick(yielder, 2, 512) == 0, "a prefill that yielded never jumps");
    const bs_turn_prefill unknown[] = { { 0, false }, { 474, true } };
    CHECK(bs_turn_pick(unknown, 2, 512) == 1, "an unknown head counts as longest");
    const bs_turn_prefill noest[] = { { 6000, true }, { 0, true } };
    CHECK(bs_turn_pick(noest, 2, 512) == 0, "a fresh prefill with no estimate never jumps");
    const bs_turn_prefill two[] = { { 9000, true }, { 700, true }, { 474, true } };
    CHECK(bs_turn_pick(two, 3, 512) == 2, "the shortest of several moves ahead");
    const bs_turn_prefill eq[] = { { 9000, true }, { 474, true }, { 474, true } };
    CHECK(bs_turn_pick(eq, 3, 512) == 1, "a tie goes to the earlier ticket");
    CHECK(bs_turn_pick(fifo, 1, 512) == 0 && bs_turn_pick(NULL, 3, 512) == 0,
          "fewer than two: nothing to reorder");
    CHECK(bs_turn_shortest_parse(NULL) && bs_turn_shortest_parse("1") &&
          !bs_turn_shortest_parse("0"), "QWEN35_BS_TURN_SHORTEST: on unless 0");
}

static void test_parse(void)
{
    printf("parse:\n");
    CHECK(bs_prefill_rr_ms_parse(NULL) == BS_PREFILL_RR_MS_DEFAULT, "unset -> default");
    CHECK(bs_prefill_rr_ms_parse("") == BS_PREFILL_RR_MS_DEFAULT, "empty -> default");
    CHECK(bs_prefill_rr_ms_parse("-3") == 0, "negative -> off");
    CHECK(bs_prefill_rr_ms_parse("8000") == 8000, "8000 kept");
    CHECK(bs_prefill_rr_ms_parse("99999999") == BS_PREFILL_RR_MS_MAX, "clamped to max");
    CHECK(!bs_prefill_rr_should_yield(0, 1e9, 3), "quantum 0 never yields");
    CHECK(!bs_prefill_rr_should_yield(100, 1e9, 0), "nobody waiting: no yield");
    CHECK(!bs_prefill_rr_should_yield(100, 99.0, 1), "inside the quantum: no yield");
    CHECK(bs_prefill_rr_should_yield(100, 100.0, 1), "quantum spent + a waiter: yield");
    CHECK(!bs_prefill_rr_pause_ok(0, 8), "wide pause: never before the first chunk");
    CHECK(bs_prefill_rr_pause_ok(1, 8) && bs_prefill_rr_pause_ok(7, 8),
          "wide pause: while a chunk is left to inject");
    CHECK(!bs_prefill_rr_pause_ok(8, 8) && !bs_prefill_rr_pause_ok(9, 8),
          "wide pause: never once every chunk is in (the head would be skipped)");
    CHECK(!bs_prefill_rr_pause_ok(1, 1), "wide pause: a one-chunk range never pauses");
}

int main(void)
{
    const int quantum_ms = bs_prefill_rr_ms_parse(getenv("QWEN35_BS_PREFILL_RR_MS"));
    const bool shortest = bs_turn_shortest_parse(getenv("QWEN35_BS_TURN_SHORTEST"));
    printf("test_bs_prefill_rr: three long seats and a short turn, quantum %d ms, "
           "shortest-first %s\n", quantum_ms, shortest ? "on" : "off");
    test_parse();
    test_turn_pick();
    if (quantum_ms > 0) {
        test_seats_advance_together(quantum_ms, shortest);
        test_alone_keeps_turn(quantum_ms);
    } else if (shortest) {
        test_short_goes_first();
    } else {
        test_seats_serialize_when_off();
    }
    if (g_failed) {
        fprintf(stderr, "test_bs_prefill_rr: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_bs_prefill_rr: all passed\n");
    return 0;
}
