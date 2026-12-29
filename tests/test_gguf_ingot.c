/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * A coded GGUF (gguf_ingot.h) against its GGUF, on the tiny Qwen4 trunk, CPU: the same keys and
 * tensor table; tensor bytes fault until acquired, equal the GGUF's once acquired (one layer, then
 * all), fault again after release; the logits of 48 decode steps and a 32-token prefill
 * bit-identical; the engine loads the .ingot trunk. A set decoder (pn_gguf_set_decoder, the K80
 * engine's hook) decodes every tensor it takes, the CPU the ones it refuses; on three lanes the
 * lanes share the tensors (one lane refusing leaves its tensors to the CPU). Red: a corrupted
 * payload byte fails its tensor's acquire; a decoder writing one wrong byte or failing fails it
 * too, on one lane or three; one changed weight byte changes the logits (the comparison can fail).
 * Releasing every tensor drops the .ingot mapping's resident pages (its coded payloads; Linux smaps); red:
 * -DPN_GGUF_INGOT_RED=1 keeps them, and that test fails.
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"
#include "ingot/container/ingot_writer.h"
#include "qwen4exp_tiny.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define DIR "build/test_qwen4exp/gguf_ingot"
#define STEPS 48
#define CAP 96

static tiny_paths g_p;
static char g_ingot[600];

static int write_ingot(void) {
    tiny_opts two = { .engram_shard = 1 };
    if (qwen4exp_tiny_write(DIR, "two", &two, &g_p) != 0)
        return -1;
    snprintf(g_ingot, sizeof(g_ingot), "%s.ingot", g_p.trunk);
    ingot_encode_options opt = { .threads = 2 };
    ingot_encode_stats st;
    return ingot_encode_file(g_p.trunk, g_ingot, &opt, &st);
}

static void on_fault(int sig) {
    (void)sig;
    _exit(42);
}

/* Whether reading *p faults (in a child, so the test survives it). */
static int reads_fault(const volatile uint8_t *p) {
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        signal(SIGSEGV, on_fault);
        signal(SIGBUS, on_fault);
        volatile uint8_t x = *p;
        (void)x;
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 42;
}

/* A coded GGUF tensor's own bytes (its .ingot entry; the GGUF's padding is a filler entry). */
static uint64_t tensor_bytes(const pn_gguf_file *c, uint64_t i) {
    const ingot_entry *e = NULL;
    return pn_gguf_coded_payload(c, c->tensors[i].name.data, &e, NULL) && e ? e->source_size : 0;
}

/* The largest tensor and an address on a page wholly inside it (NULL if none). */
static const uint8_t *interior(const pn_gguf_file *f, uint64_t *which) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint64_t best = 0;
    for (uint64_t i = 1; i < f->n_tensors; i++)
        if (tensor_bytes(f, i) > tensor_bytes(f, best))
            best = i;
    *which = best;
    const uintptr_t lo = (uintptr_t)f->data + f->tensors[best].offset;
    const uintptr_t first = (lo + page - 1) / page * page;
    return first + page <= lo + tensor_bytes(f, best) ? (const uint8_t *)first : NULL;
}

static bool pick_blk0(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "blk.0.", 6) == 0;
}

/* Tensors whose bytes differ from the GGUF's (only the picked ones; pick NULL = all). */
static int bytes_differ(const pn_gguf_file *g, const pn_gguf_file *c, pn_gguf_tensor_pick pick) {
    int bad = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &g->tensors[i];
        if (pick && !pick(t->name.data, NULL))
            continue;
        const uint64_t own = tensor_bytes(c, i);
        bad += own == 0 || memcmp((const uint8_t *)g->data + t->offset,
                                  (const uint8_t *)c->data + c->tensors[i].offset,
                                  (size_t)own) != 0;
    }
    return bad;
}

static void test_header_and_table_equal(void) {
    pn_gguf_file *g = pn_gguf_open(g_p.trunk), *c = pn_gguf_open_any(g_ingot);
    ASSERT_NOT_NULL(g);
    ASSERT_NOT_NULL(c);
    if (!g || !c)
        return;
    ASSERT_TRUE(!pn_gguf_is_coded(g) && pn_gguf_is_coded(c));
    ASSERT_INT_EQ(1, pn_gguf_ingot_probe(g_ingot));
    ASSERT_INT_EQ(0, pn_gguf_ingot_probe(g_p.trunk));
    ASSERT_TRUE(g->n_tensors == c->n_tensors && g->n_kv == c->n_kv && g->data_size == c->data_size);
    ASSERT_TRUE((const uint8_t *)g->data - (const uint8_t *)g->mmap_base ==
                (const uint8_t *)c->data - (const uint8_t *)c->mmap_base);
    int bad = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const pn_gguf_tensor_info *a = &g->tensors[i], *b = &c->tensors[i];
        bad += strcmp(a->name.data, b->name.data) != 0 || a->type != b->type ||
               a->offset != b->offset || a->n_dims != b->n_dims ||
               memcmp(a->dims, b->dims, sizeof(a->dims)) != 0;
    }
    ASSERT_INT_EQ(0, bad);
    pn_qwen4exp_hparams ha, hb;
    ASSERT_TRUE(pn_qwen4exp_read_hparams(g, &ha) == 0 && pn_qwen4exp_read_hparams(c, &hb) == 0 &&
                ha.n_layer == hb.n_layer && ha.n_vocab == hb.n_vocab && ha.n_embd == hb.n_embd);
    pn_gguf_close(g);
    pn_gguf_close(c);
}

static void test_acquire_and_release(void) {
    pn_gguf_file *g = pn_gguf_open(g_p.trunk), *c = pn_gguf_open_any(g_ingot);
    ASSERT_TRUE(g && c);
    if (!g || !c)
        return;
    uint64_t big = 0;
    const uint8_t *in = interior(c, &big);
    ASSERT_NOT_NULL(in);
    if (!in)
        return;
    printf("    largest tensor %s (%llu B)\n", c->tensors[big].name.data,
           (unsigned long long)tensor_bytes(c, big));
    ASSERT_TRUE(reads_fault(in));                      /* not decoded: faults */
    ASSERT_INT_EQ(0, pn_gguf_acquire(c, pick_blk0, NULL, 2));
    ASSERT_INT_EQ(0, bytes_differ(g, c, pick_blk0));   /* one layer, decoded in place */
    ASSERT_TRUE(strncmp(c->tensors[big].name.data, "blk.0.", 6) == 0 || reads_fault(in));
    ASSERT_INT_EQ(0, pn_gguf_acquire(c, NULL, NULL, 0));
    ASSERT_INT_EQ(0, bytes_differ(g, c, NULL));        /* every tensor */
    ASSERT_TRUE(!reads_fault(in));
    pn_gguf_release(c, NULL, NULL);
    ASSERT_TRUE(reads_fault(in));                      /* given back */
    ASSERT_INT_EQ(0, pn_gguf_acquire(c, NULL, NULL, 2));
    ASSERT_INT_EQ(0, bytes_differ(g, c, NULL));        /* and decoded again */
    ASSERT_INT_EQ(0, pn_gguf_acquire(g, NULL, NULL, 2)); /* a plain GGUF: nothing to do */
    pn_gguf_close(g);
    pn_gguf_close(c);
}

/* Rss (kB) of this process's mapping that holds p (/proc/self/smaps), or -1 without smaps (not Linux). */
static long mapping_rss_kb(const void *p) {
    FILE *f = fopen("/proc/self/smaps", "r");
    char line[512];
    int in = 0;
    long rss = -1;
    while (f && rss < 0 && fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' '))
            in = (uintptr_t)p >= lo && (uintptr_t)p < hi;
        else if (in && strncmp(line, "Rss:", 4) == 0)
            rss = atol(line + 4);
    }
    if (f)
        fclose(f);
    return rss;
}

/* A released tensor's coded payload leaves the process: the .ingot mapping's resident pages, all of the
 * payloads once every tensor decoded, go when every tensor is released (Linux: smaps). */
static void test_release_drops_payload_pages(void) {
    pn_gguf_file *c = pn_gguf_open_any(g_ingot);
    ASSERT_NOT_NULL(c);
    if (!c)
        return;
    uint64_t big = 0, size = 0;
    ASSERT_NOT_NULL(interior(c, &big));
    const uint8_t *payload = pn_gguf_coded_payload(c, c->tensors[big].name.data, NULL, &size);
    ASSERT_NOT_NULL(payload);
    if (!payload || mapping_rss_kb(payload) < 0) {
        printf("    [SKIP] no /proc/self/smaps\n");
        pn_gguf_close(c);
        return;
    }
    ASSERT_INT_EQ(0, pn_gguf_acquire(c, NULL, NULL, 2));
    const long held = mapping_rss_kb(payload);
    pn_gguf_release(c, NULL, NULL);
    const long after = mapping_rss_kb(payload);
    printf("    .ingot mapping resident: %ld kB decoded, %ld kB released (largest payload %llu B)\n", held, after,
           (unsigned long long)size);
    ASSERT_TRUE(held >= (long)(size / 1024));
    ASSERT_TRUE(after * 4 < held);
    pn_gguf_close(c);
}

/* Every thread count decodes the same bytes (one decode_many call across the picked tensors). */
static void test_acquire_any_threads(void) {
    pn_gguf_file *g = pn_gguf_open(g_p.trunk);
    ASSERT_NOT_NULL(g);
    const int threads[] = {1, 3, 8};
    for (int k = 0; g && k < 3; k++) {
        pn_gguf_file *c = pn_gguf_open_any(g_ingot);
        ASSERT_NOT_NULL(c);
        if (!c)
            break;
        ASSERT_INT_EQ(0, pn_gguf_acquire(c, NULL, NULL, threads[k]));
        ASSERT_INT_EQ(0, bytes_differ(g, c, NULL));
        pn_gguf_close(c);
    }
    pn_gguf_close(g);
}

/* Red: one payload byte of the largest tensor flipped in a copy fails that tensor's acquire. */
static void test_red_corrupt_payload_refused(void) {
    pn_gguf_file *c = pn_gguf_open_any(g_ingot);
    ASSERT_NOT_NULL(c);
    if (!c)
        return;
    uint64_t big = 0;
    interior(c, &big);
    const ingot_entry *e = NULL;
    uint64_t size = 0;
    ASSERT_NOT_NULL(pn_gguf_coded_payload(c, c->tensors[big].name.data, &e, &size));
    const uint64_t flip = e ? e->payload_offset + size / 2 : 0;
    pn_gguf_close(c);
    char red[640];
    snprintf(red, sizeof(red), "%s.red.ingot", g_p.trunk);
    FILE *src = fopen(g_ingot, "rb"), *dst = fopen(red, "wb");
    for (uint64_t i = 0; src && dst; i++) {
        int ch = fgetc(src);
        if (ch == EOF)
            break;
        fputc(i == flip ? ch ^ 0x41 : ch, dst);
    }
    if (src)
        fclose(src);
    if (dst)
        fclose(dst);
    c = pn_gguf_open_any(red);
    ASSERT_NOT_NULL(c);
    if (c)
        ASSERT_INT_EQ(-1, pn_gguf_acquire(c, NULL, NULL, 2));
    pn_gguf_close(c);
}

/* A decoder standing in for the K80 engine: the GGUF's own bytes for each entry (or a refusal, a
 * failure, or one flipped byte of the largest tensor). Each lane counts its own calls. */
typedef struct {
    const pn_gguf_file *g;
    int mode;   /* 0 copy, 1 refuse (EUNSUPPORTED), 2 fail (ECORRUPT), 3 flip a byte of the largest,
                   4 lane 2 refuses */
    uint64_t largest;
    int calls[PN_GGUF_MAX_LANES];
    int slow;   /* sleep per call (ms), so every lane gets work */
} fake_decoder;

static int fake_decode(void *ctx, int lane, const ingot_entry *e, const uint8_t *payload,
                       uint64_t size, uint8_t *dst) {
    fake_decoder *d = ctx;
    (void)payload;
    (void)size;
    d->calls[lane]++;
    if (d->slow)
        usleep((useconds_t)d->slow * 1000);
    if (d->mode == 1 || (d->mode == 4 && lane == 2))
        return -INGOT_EUNSUPPORTED;
    if (d->mode == 2)
        return -INGOT_ECORRUPT;
    memcpy(dst, (const uint8_t *)d->g->mmap_base + e->source_offset, (size_t)e->source_size);
    if (d->mode == 3 && e->source_size == d->largest)
        dst[e->source_size / 2] ^= 0x10;
    return 0;
}

/* Acquire every tensor through a fake decoder in `mode` on `lanes`; its rc, total calls, lanes
 * that were called and differing tensors. */
static int acquire_lanes(int mode, int lanes, int *calls, int *used, int *differ) {
    pn_gguf_file *g = pn_gguf_open(g_p.trunk), *c = pn_gguf_open_any(g_ingot);
    if (!g || !c) {
        pn_gguf_close(g);
        pn_gguf_close(c);
        return -2;
    }
    uint64_t big = 0;
    interior(c, &big);
    fake_decoder d = { g, mode, tensor_bytes(c, big), {0}, lanes > 1 ? 5 : 0 };
    pn_gguf_set_decoder(c, fake_decode, &d, lanes);
    const int rc = pn_gguf_acquire(c, NULL, NULL, 2);
    *calls = *used = 0;
    for (int l = 0; l < PN_GGUF_MAX_LANES; l++) {
        *calls += d.calls[l];
        *used += d.calls[l] > 0;
    }
    *differ = rc == 0 ? bytes_differ(g, c, NULL) : -1;
    pn_gguf_close(g);
    pn_gguf_close(c);
    return rc;
}

static int acquire_with(int mode, int *calls, int *differ) {
    int used = 0;
    return acquire_lanes(mode, 1, calls, &used, differ);
}

static void test_set_decoder_decodes(void) {
    int calls = 0, differ = 0;
    ASSERT_INT_EQ(0, acquire_with(0, &calls, &differ));
    ASSERT_TRUE(calls > 0);
    ASSERT_INT_EQ(0, differ);
    ASSERT_INT_EQ(0, acquire_with(1, &calls, &differ));   /* refused: the CPU decodes */
    ASSERT_TRUE(calls > 0);
    ASSERT_INT_EQ(0, differ);
}

/* Red: a decoder's wrong byte fails its tensor's hash; a decoder's error fails the acquire. */
static void test_red_set_decoder_checked(void) {
    int calls = 0, differ = 0;
    ASSERT_INT_EQ(-1, acquire_with(3, &calls, &differ));
    ASSERT_INT_EQ(-1, acquire_with(2, &calls, &differ));
    ASSERT_INT_EQ(1, calls);
}

/* Three lanes share the tensors and decode them all (lane 2 refusing: the CPU takes its share). */
static void test_lanes_share_tensors(void) {
    int calls = 0, used = 0, differ = 0;
    ASSERT_INT_EQ(0, acquire_lanes(0, 3, &calls, &used, &differ));
    ASSERT_INT_EQ(3, used);
    ASSERT_INT_EQ(0, differ);
    ASSERT_INT_EQ(0, acquire_lanes(4, 3, &calls, &used, &differ));
    ASSERT_INT_EQ(3, used);
    ASSERT_INT_EQ(0, differ);
}

/* Red: on three lanes a wrong byte still fails its tensor's hash, an error the acquire. */
static void test_red_lanes_checked(void) {
    int calls = 0, used = 0, differ = 0;
    ASSERT_INT_EQ(-1, acquire_lanes(3, 3, &calls, &used, &differ));
    ASSERT_INT_EQ(-1, acquire_lanes(2, 3, &calls, &used, &differ));
    ASSERT_TRUE(calls <= 3);   /* each lane stops at its first failure or the others' */
}

/* Steps and a prefill of the same tokens on both models; how many logit rows differ (-1: a model
 * or session failed). poke: change one byte of the coded model's largest tensor first. */
static int logits_differ(int poke) {
    pn_gguf_file *g1 = pn_gguf_open(g_p.trunk), *g2 = pn_gguf_open_any(g_ingot);
    int ok = g1 && g2 && pn_gguf_acquire(g2, NULL, NULL, 0) == 0;
    if (ok && poke) {   /* one code of token 5's embedding row (the first token fed) */
        uint8_t *p = pn_gguf_tensor_data(g2, "token_embd.weight");
        const pn_gguf_tensor_info *t = pn_gguf_find_tensor(g2, "token_embd.weight");
        const size_t rb = t ? pn_gguf_type_size(t->type, (size_t)t->dims[0]) : 0;
        ok = p && rb > 8;
        if (ok)
            p[5 * rb + 7] ^= 0x01;
    }
    pn_qwen4exp_model *ma = ok ? pn_qwen4exp_load(g1, g_p.engram) : NULL;
    pn_qwen4exp_model *mb = ok ? pn_qwen4exp_load(g2, g_p.engram) : NULL;
    pn_qwen4exp_session *sa = ma ? pn_qwen4exp_session_new(ma, CAP) : NULL;
    pn_qwen4exp_session *sb = mb ? pn_qwen4exp_session_new(mb, CAP) : NULL;
    int differ = sa && sb ? 0 : -1;
    const int V = ma ? ma->hp.n_vocab : 0;
    float *la = malloc((size_t)V * sizeof(float) + 1), *lb = malloc((size_t)V * sizeof(float) + 1);
    uint32_t toks[STEPS];
    for (int t = 0; t < STEPS; t++)
        toks[t] = (uint32_t)((t * 37 + 5) % (V ? V : 1));
    for (int t = 0; differ >= 0 && t < STEPS; t++) {
        if (pn_qwen4exp_session_step(sa, toks[t], la, NULL) != 0 ||
            pn_qwen4exp_session_step(sb, toks[t], lb, NULL) != 0) {
            differ = -1;
            break;
        }
        differ += memcmp(la, lb, (size_t)V * sizeof(float)) != 0;
    }
    pn_qwen4exp_session_free(sa);
    pn_qwen4exp_session_free(sb);
    sa = differ >= 0 ? pn_qwen4exp_session_new(ma, CAP) : NULL;
    sb = differ >= 0 ? pn_qwen4exp_session_new(mb, CAP) : NULL;
    if (differ >= 0 && (!sa || !sb || pn_qwen4exp_session_prefill(sa, toks, 32, la, NULL) != 0 ||
                        pn_qwen4exp_session_prefill(sb, toks, 32, lb, NULL) != 0))
        differ = -1;
    else if (differ >= 0)
        differ += memcmp(la, lb, (size_t)V * sizeof(float)) != 0;
    pn_qwen4exp_session_free(sa);
    pn_qwen4exp_session_free(sb);
    free(la);
    free(lb);
    pn_qwen4exp_free(ma);
    pn_qwen4exp_free(mb);
    pn_gguf_close(g1);
    pn_gguf_close(g2);
    return differ;
}

static void test_logits_bit_identical(void) {
    int differ = logits_differ(0);
    printf("    %d steps + a 32-token prefill: %d logit rows differ\n", STEPS, differ);
    ASSERT_INT_EQ(0, differ);
}

static void test_red_changed_weight_changes_logits(void) {
    int differ = logits_differ(1);
    printf("    one weight byte changed: %d logit rows differ (-1: failed)\n", differ);
    ASSERT_TRUE(differ > 0);
}

static void test_engine_loads_ingot_trunk(void) {
    pn_load_opts with = { .cpu_only = true, .engram_path = g_p.engram };
    pn_model *m = pn_load_ex(g_ingot, &with);
    ASSERT_NOT_NULL(m);
    pn_model_free(m);
}

int main(void) {
    printf("test_gguf_ingot\n");
    if (write_ingot() != 0) {
        printf("  cannot write the tiny trunk .ingot -- FAIL\n");
        return 1;
    }
    RUN_TEST(header_and_table_equal);
    RUN_TEST(acquire_and_release);
    RUN_TEST(release_drops_payload_pages);
    RUN_TEST(acquire_any_threads);
    RUN_TEST(red_corrupt_payload_refused);
    RUN_TEST(set_decoder_decodes);
    RUN_TEST(red_set_decoder_checked);
    RUN_TEST(lanes_share_tensors);
    RUN_TEST(red_lanes_checked);
    RUN_TEST(logits_bit_identical);
    RUN_TEST(red_changed_weight_changes_logits);
    RUN_TEST(engine_loads_ingot_trunk);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
