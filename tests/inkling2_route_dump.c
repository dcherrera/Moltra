/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini on p150, plan 2.1: the routing census dump. Runs the CPU forward (release-exact) over a token
 * file and writes every MoE routing decision: for each token, for each of the 48 visits in order, the cache slot
 * and the top-k expert ids in rank order.
 *
 *   inkling2_route_dump MODEL.gguf TOKENS OUT.route [MAX_TOKENS [THREADS]]
 *
 * MODEL is the release-exact GGUF (foundry ft_tt_release_gguf), or a metadata GGUF with PN_FTTW_ORACLE set.
 * TOKENS holds token ids as decimal numbers separated by anything else; a TOKENS path ending in ".txt" is text,
 * tokenized with the model GGUF's own vocab and merges (Pantheon's BPE, pn_bpe_encode; its pre-tokenizer is the
 * GGUF's `tokenizer.ggml.pre` if supported, else the GPT-2 split, said on stderr) and the ids written to TOKENS.ids.
 * OUT.route: a 32-byte header (magic "IKRT", version 1, tokens, visits a token, k, n_layer, core_start,
 * core_end, n_expert; u32 little-endian), then tokens x visits records of 1 + k bytes: slot, then the k ids.
 * Exits non-zero unless every token produced exactly `visits` routing records of k distinct in-range ids.
 * Prints tokens/s and the logits fnv64 (two runs over the same tokens must print the same).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/models/inkling2.h"

#ifdef USE_THREADS
#include "threadpool/threadpool.h"
#endif

#define ROUTE_VERSION 1u

typedef struct {
    unsigned char *records; /* visits x (1 + k) bytes of the current token */
    int visits, k, n_expert, bad;
} route_sink;

static void on_trace(const char *name, int slot, const float *v, int n, void *user) {
    route_sink *sink = user;
    unsigned char *r;

    if (strcmp(name, "ffn_route") != 0)
        return;
    if (n != sink->k || slot < 0 || slot > 255 || sink->visits >= 64) {
        sink->bad = 1;
        return;
    }
    r = sink->records + (size_t)sink->visits * (size_t)(1 + sink->k);
    r[0] = (unsigned char)slot;
    for (int t = 0; t < n; t++) {
        const int id = (int)v[t];

        if ((float)id != v[t] || id < 0 || id >= sink->n_expert || id > 255)
            sink->bad = 1;
        for (int u = 0; u < t; u++)
            sink->bad |= r[1 + u] == (unsigned char)id;
        r[1 + t] = (unsigned char)id;
    }
    sink->visits++;
}

/** Token ids of the text file `path` from the model's own tokenizer; the ids also written to `path`.ids. */
static int *tokenize_text(pn_ik_model *m, const char *path, int *count) {
    FILE *f = fopen(path, "rb");
    char *text = NULL, ids_path[4096];
    long size;
    int *ids = NULL;
    ft_tokenizer *tok;

    if (!f || fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0 ||
        !(text = malloc((size_t)size + 1)) || fread(text, 1, (size_t)size, f) != (size_t)size) {
        if (f)
            fclose(f);
        free(text);
        return NULL;
    }
    fclose(f);
    text[size] = '\0';
    tok = pn_tokenizer_from_gguf(m->gguf);
    if (tok)
        ids = pn_bpe_encode(tok, text, count);
    free(text);
    snprintf(ids_path, sizeof ids_path, "%s.ids", path);
    if (ids && (f = fopen(ids_path, "w"))) {
        for (int i = 0; i < *count; i++)
            fprintf(f, "%d\n", ids[i]);
        fclose(f);
    }
    return ids;
}

/** Token ids from `path`: every maximal run of decimal digits. */
static int *read_tokens(const char *path, int *count) {
    FILE *f = fopen(path, "rb");
    int *ids = NULL, n = 0, cap = 0, c, in = 0;
    long value = 0;

    if (!f)
        return NULL;
    while ((c = fgetc(f)) != EOF || in) {
        if (c >= '0' && c <= '9') {
            value = value * 10 + (c - '0');
            in = 1;
            continue;
        }
        if (in) {
            if (n == cap) {
                int *grown = realloc(ids, (size_t)(cap = cap ? 2 * cap : 4096) * sizeof(int));
                if (!grown) {
                    free(ids);
                    fclose(f);
                    return NULL;
                }
                ids = grown;
            }
            ids[n++] = (int)value;
            value = 0;
            in = 0;
        }
        if (c == EOF)
            break;
    }
    fclose(f);
    *count = n;
    return ids;
}

static void put_u32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v, p[1] = (unsigned char)(v >> 8), p[2] = (unsigned char)(v >> 16), p[3] = (unsigned char)(v >> 24);
}

int main(int argc, char **argv) {
    pn_ik_model *m;
    pn_ik_state *s;
    route_sink sink = {0};
    unsigned char header[32] = {'I', 'K', 'R', 'T'};
    int n = 0, *tokens, expected, failed = 0;
    float *logits;
    uint64_t h = 0xcbf29ce484222325ull;
    struct timespec t0, t1;
    FILE *out;

    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf TOKENS OUT.route [MAX_TOKENS [THREADS]]\n", argv[0]);
        return 2;
    }
#ifdef USE_THREADS
    fw_pool *pool = argc > 5 && atoi(argv[5]) > 1 ? fw_pool_new(atoi(argv[5])) : NULL;
    pn_qmv_set_pool(pool);
#endif
    m = pn_ik_model_load(argv[1]);
    if (!m)
        return 1;
    {
        const size_t len = strlen(argv[2]);

        tokens = len > 4 && strcmp(argv[2] + len - 4, ".txt") == 0 ? tokenize_text(m, argv[2], &n)
                                                                   : read_tokens(argv[2], &n);
    }
    if (!tokens || n == 0)
        return fprintf(stderr, "no tokens in %s\n", argv[2]), 1;
    if (argc > 4 && atoi(argv[4]) > 0 && atoi(argv[4]) < n)
        n = atoi(argv[4]);
    expected = m->hp.core_start + m->hp.passes * (m->hp.core_end - m->hp.core_start) + (m->hp.n_layer - m->hp.core_end);
    sink.k = m->hp.n_expert_used;
    sink.n_expert = m->hp.n_expert;
    sink.records = malloc((size_t)64 * (size_t)(1 + sink.k));
    logits = malloc((size_t)m->hp.vocab * sizeof(float));
    s = pn_ik_state_new(m, n + 1);
    out = fopen(argv[3], "wb");
    if (!sink.records || !logits || !s || !out)
        return fprintf(stderr, "setup failed\n"), 1;
    put_u32(header + 4, ROUTE_VERSION);
    put_u32(header + 8, (uint32_t)n);
    put_u32(header + 12, (uint32_t)expected);
    put_u32(header + 16, (uint32_t)sink.k);
    put_u32(header + 20, (uint32_t)m->hp.n_layer);
    put_u32(header + 24, (uint32_t)(m->hp.core_start | (m->hp.core_end << 8) | (m->hp.passes << 16)));
    put_u32(header + 28, (uint32_t)m->hp.n_expert);
    fwrite(header, 1, sizeof(header), out);
    pn_ik_set_trace(on_trace, &sink);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int t = 0; t < n && !failed; t++) {
        sink.visits = 0;
        if (tokens[t] < 0 || tokens[t] >= m->hp.vocab || pn_ik_step(m, s, tokens[t], logits) != 0) {
            fprintf(stderr, "token %d (id %d): the forward failed\n", t, tokens[t]);
            failed = 1;
            break;
        }
        if (sink.visits != expected || sink.bad) {
            fprintf(stderr, "token %d: %d routing records (want %d)%s\n", t, sink.visits, expected,
                    sink.bad ? ", malformed" : "");
            failed = 1;
            break;
        }
        fwrite(sink.records, 1, (size_t)expected * (size_t)(1 + sink.k), out);
        for (size_t i = 0; i < (size_t)m->hp.vocab * sizeof(float); i++)
            h = (h ^ ((const unsigned char *)logits)[i]) * 0x100000001b3ull;
        if ((t + 1) % 64 == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            fprintf(stderr, "%d tokens, %.3f tok/s\n", t + 1,
                    (t + 1) / ((double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec)));
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    pn_ik_set_trace(NULL, NULL);
    failed |= fclose(out) != 0;
    printf("tokens %d, visits a token %d, k %d, %.3f tok/s, logits fnv64 %016llx: %s\n", n, expected, sink.k,
           n / ((double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec)), (unsigned long long)h,
           failed ? "FAIL" : "ok");
    pn_ik_state_free(s);
    pn_ik_model_free(m);
    free(sink.records);
    free(logits);
    free(tokens);
    return failed;
}
