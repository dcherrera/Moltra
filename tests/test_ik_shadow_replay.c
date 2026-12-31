/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The shadow's card replays (kind 7, inkling2_attnprobe.h) on the tiny inkling2_loop model, with CPU stand-ins for
 * the card: the mix hook is foundry's ikres model (pn_ik_mix_model, hi / lo or FT_IKR_X_ALL) packed bf16 nearest-even,
 * the route hook the CPU router (sigmoid + bias, top-k) on the hook's bf16 input. So every replay must equal its model:
 *   - every kind-7 variant ran on every record; rmix's set == mixcardb's, rmix32's == mixc32b's (the models with the
 *     card's bf16 pack), rrt's == ref64's, rmix32rt's == rmix32's on every record;
 *   - the mix output equal to its model's bf16 (and within 1 ulp) on every record, the router sets equal on every one;
 *   - the trajectory's logits with the replays == without a shadow, byte for byte;
 *   - a CPU-only shadow (no hooks) writes the kind-7 variants ids -1; PN_IK_SHADOW_MIXONLY runs only ref64, base,
 *     the mix variants and the kind-8 attention-side forms (build 20).
 * --red: the stand-ins run each mix in the other form and shift the router's ids: the replay checks must fail.
 * --red-ulp: the mix stand-in moves one element 2 ulp: the equal and within-1-ulp checks must fail.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../src/models/inkling2.h"
#include "../src/models/inkling2_attnprobe.h"
#include "inkling2_tiny.h"
#include "../src/oracle/inkling2_mix_model.h"
#include "tt/tests/ft_tt_ikres_model.h"

#define DIR "build/test_ik_shadow_replay"
#define GGUF DIR "/tiny.gguf"
#define POSITIONS 10
#define NV PN_IK_PROBE_NV

static int g_checks, g_fails, g_red;

static void check(int ok, const char *what) {
    g_checks++;
    if (!ok)
        g_fails++;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

static float bf16_rne(float v) {
    uint32_t b;

    memcpy(&b, &v, sizeof b);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &b, sizeof v);
    return v;
}

static int fake_mix(void *user, int layer, const float *const *rows, int nr, int norm, int mix32, float *out) {
    const pn_ik_model *m = user;
    const pn_ik_layer *L = &m->layers[layer];
    const int E = m->hp.n_embd;

    if (g_red == 1)
        mix32 = !mix32;
    pn_ik_mix_model(rows, nr, L->ffn_query, 1, E, norm ? L->ffn_norm : NULL, m->hp.eps, mix32 ? FT_IKR_X_ALL : 0u, out);
    for (int i = 0; i < E; i++)
        out[i] = bf16_rne(out[i]);
    if (g_red == 2) {
        int ex;

        (void)frexpf(out[0], &ex);
        out[0] += ldexpf(2.0f, ex - 8);
    }
    return 0;
}

static int fake_route(void *user, int layer, const float *x, int *ids) {
    const pn_ik_model *m = user;
    const pn_ik_layer *L = &m->layers[layer];
    const int n = m->hp.n_expert, k = m->hp.n_expert_used;
    float s[64];
    int taken[64] = {0};

    pn_qmv(&L->router, x, s);
    for (int e = 0; e < n; e++)
        s[e] = 1.0f / (1.0f + expf(-s[e])) + (L->router_bias ? L->router_bias[e] : 0.0f);
    for (int t = 0; t < k; t++) {
        int best = -1;

        for (int e = 0; e < n; e++)
            if (!taken[e] && (best < 0 || s[e] > s[best]))
                best = e;
        taken[best] = 1;
        ids[t] = g_red == 1 ? (best + 1) % n : best;
    }
    return 0;
}

typedef struct {
    int32_t head[4];
    int16_t ids[NV][16];
    float rec[NV][7];
} record;

/* The model's forward over POSITIONS tokens: logits to `logits`, the shadow to `path` (NULL: none). 0 or -1. */
static int run(pn_ik_model *m, const char *path, float *logits) {
    pn_ik_state *s = pn_ik_state_new(m, POSITIONS + 1);
    FILE *f = path ? fopen(path, "wb") : NULL;
    int rc = s && (!path || f) ? 0 : -1;

    pn_ik_set_shadow(f);
    for (int p = 0; p < POSITIONS && rc == 0; p++)
        rc = pn_ik_step(m, s, 17 + 23 * p, logits + (size_t)p * (size_t)m->hp.vocab);
    pn_ik_set_shadow(NULL);
    if (f && fclose(f) != 0)
        rc = -1;
    pn_ik_state_free(s);
    return rc;
}

static int load(const char *path, int k, record *r, int max) {
    FILE *f = fopen(path, "rb");
    int n = 0;

    if (!f)
        return -1;
    while (n < max && fread(r[n].head, sizeof r[n].head, 1, f) == 1) {
        for (int v = 0; v < NV; v++)
            if (fread(r[n].ids[v], sizeof(int16_t), (size_t)k, f) != (size_t)k ||
                fread(r[n].rec[v], sizeof(float), 7, f) != 7) {
                fclose(f);
                return -1;
            }
        n++;
    }
    fclose(f);
    return n;
}

static int vindex(const char *name) {
    for (int v = 0; v < NV; v++)
        if (strcmp(pn_ik_probe_variants[v].name, name) == 0)
            return v;
    abort();
}

static int same_set(const int16_t *a, const int16_t *b, int k) {
    for (int t = 0; t < k; t++) {
        int in = 0;

        for (int u = 0; u < k; u++)
            in |= a[t] == b[u];
        if (!in)
            return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    static record rp[4096], cpu[4096], mo[4096];
    pn_ik_model *m;
    float *plain, *shadowed;
    int k, n, nc, nm, ran = 1, sets = 1, equal = 1, within = 1, routes = 1, cpu_off = 1, mixonly = 1, packed = 0,
        inputs = 1;
    char what[160];

    g_red = argc > 1 && strcmp(argv[1], "--red") == 0 ? 1 : argc > 1 && strcmp(argv[1], "--red-ulp") == 0 ? 2 : 0;
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    if (inkling2_tiny_write(GGUF, 0) != 0 || !(m = pn_ik_model_load(GGUF)))
        return fprintf(stderr, "the tiny model did not load\n"), 1;
    m->moe_bf16 = 1; /* the floor the shadow runs on */
    k = m->hp.n_expert_used;
    plain = calloc((size_t)POSITIONS * (size_t)m->hp.vocab, sizeof(float));
    shadowed = calloc((size_t)POSITIONS * (size_t)m->hp.vocab, sizeof(float));
    if (!plain || !shadowed || run(m, NULL, plain) != 0 || run(m, DIR "/cpu.shadow", shadowed) != 0)
        return fprintf(stderr, "the CPU runs failed\n"), 1;
    m->replay_mix = fake_mix, m->replay_route = fake_route, m->replay_user = m;
    if (run(m, DIR "/replay.shadow", shadowed) != 0)
        return fprintf(stderr, "the replay run failed\n"), 1;
    check(memcmp(plain, shadowed, (size_t)POSITIONS * (size_t)m->hp.vocab * sizeof(float)) == 0,
          "the trajectory with the replays == without a shadow (logits bytes)");
    setenv("PN_IK_SHADOW_MIXONLY", "1", 1);
    if (run(m, DIR "/mixonly.shadow", shadowed) != 0)
        return fprintf(stderr, "the mix-only run failed\n"), 1;
    unsetenv("PN_IK_SHADOW_MIXONLY");
    n = load(DIR "/replay.shadow", k, rp, 4096);
    nc = load(DIR "/cpu.shadow", k, cpu, 4096);
    nm = load(DIR "/mixonly.shadow", k, mo, 4096);
    snprintf(what, sizeof what, "records: %d replay, %d CPU-only, %d mix-only (one a visit, all equal, > 0)", n, nc, nm);
    check(n > 0 && n == nc && n == nm, what);
    {
        const int rrt = vindex("rrt"), rmix = vindex("rmix"), r32 = vindex("rmix32"), r32rt = vindex("rmix32rt");
        const int mixcardb = vindex("mixcardb"), mixc32b = vindex("mixc32b");
        const int pairs[4][2] = {{rrt, 0}, {rmix, mixcardb}, {r32, mixc32b}, {r32rt, r32}};
        const int mixcard = vindex("mixcard"), mixc32 = vindex("mixc32");

        for (int i = 0; i < n && n == nc && n == nm; i++) {
            /* rec[5]: the router input's error vs ref64 */
            packed |= rp[i].rec[mixcardb][5] != rp[i].rec[mixcard][5] && rp[i].rec[mixc32b][5] != rp[i].rec[mixc32][5];
            inputs &= rp[i].rec[rmix][5] == rp[i].rec[mixcardb][5] && rp[i].rec[r32][5] == rp[i].rec[mixc32b][5];
            for (int p = 0; p < 4; p++) {
                const int v = pairs[p][0];

                ran &= rp[i].ids[v][0] >= 0 && rp[i].ids[pairs[p][1]][0] >= 0;
                sets &= same_set(rp[i].ids[v], rp[i].ids[pairs[p][1]], k);
                cpu_off &= cpu[i].ids[v][0] == -1;
                if (pn_ik_probe_variants[v].flags & (PN_IK_RP_MIX | PN_IK_RP_MIX32))
                    equal &= rp[i].rec[v][2] == 0.0f, within &= rp[i].rec[v][3] == 0.0f;
                if (pn_ik_probe_variants[v].flags & PN_IK_RP_ROUTE)
                    routes &= rp[i].rec[v][4] == 1.0f;
            }
            for (int v = 0; v < NV; v++) {
                const int kind = pn_ik_probe_variants[v].kind, run_it = v == 0 || kind == 3 || kind >= 7 || kind == 4;

                mixonly &= run_it ? mo[i].ids[v][0] >= 0 || kind == 7 : mo[i].ids[v][0] == -1;
                if (kind == 4 || kind == 8 || kind == 3 || v == 0)
                    mixonly &= same_set(mo[i].ids[v], rp[i].ids[v], k);
            }
        }
    }
    check(ran, "every kind-7 variant and its model ran on every record");
    check(sets, "rrt == ref64, rmix == mixcardb, rmix32 == mixc32b, rmix32rt == rmix32 (sets) on every record");
    check(packed, "the bf16-pack models move the router input (mixcardb vs mixcard, mixc32b vs mixc32, some record)");
    check(inputs, "rmix's and rmix32's router inputs == mixcardb's and mixc32b's on every record");
    check(equal, "the replayed mix == its model's bf16 on every element of every record");
    check(within, "the replayed mix within 1 bf16 ulp of its model's on every record");
    check(routes, "the replayed router's set == the CPU router's on every record");
    check(cpu_off, "a CPU-only shadow writes the kind-7 variants ids -1");
    check(mixonly, "mix-only: ref64, base and the mix variants as the full shadow's, the rest ids -1");
    printf("%s: %d checks, %d failed%s\n", g_fails ? "FAIL" : "PASS", g_checks, g_fails, g_red ? " (red)" : "");
    pn_ik_model_free(m);
    free(plain), free(shadowed);
    return g_fails ? 1 : 0;
}
