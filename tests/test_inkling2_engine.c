/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_inkling2_engine.c
 * @brief  Inkling 2 Mini in the engine, on the tiny inkling2_loop model (tests/inkling2_tiny.h): pn_load,
 *         pn_state and the forward entry against the CPU reference called directly.
 * GATES
 *   - pn_load detects PN_ARCH_INKLING2 and fills the config (vocab, layers, experts);
 *   - the engine's forward logits BYTE-IDENTICAL to pn_ik_step's at every position of the prompt and of a greedy
 *     continuation (the reference's own state, the same token ids);
 *   - pn_generate at temperature 0: the text of that greedy continuation (ids decoded as the engine decodes);
 *   - after pn_state_reset the same text again; a second state on the same model the same text;
 *   - reds: the reference fed a different first token differs in logits and in text (so both compares can fail).
 * Usage: tests/test_inkling2_engine (writes build/test_inkling2_engine/tiny.gguf)
 * @status New 2026-12-17.
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/pantheon.h"
#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/models/inkling2.h"
#include "inkling2_tiny.h"
#include "tensor/tensor.h"
#include "tokenizer/tokenizer.h"

#define DIR "build/test_inkling2_engine"
#define GGUF DIR "/tiny.gguf"
#define PROMPT "the state of the world and the people"
#define NEW_TOKENS 16
#define MAX_IDS 256

static int g_checks, g_fails;

static void check(int ok, const char *what) {
    g_checks++;
    if (!ok)
        g_fails++;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

static int argmax(const float *v, int n) {
    int best = 0;

    for (int i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

/* The reference run: prompt ids (the first replaced by `first` when >= 0), then greedy to NEW_TOKENS or EOS.
 * Writes every position's logits to `logits` ([positions][vocab]) and the generated ids; returns their count. */
static int reference_run(const int *prompt, int n_prompt, int first, int eos, float *logits, int *ids,
                         int *positions) {
    pn_ik_model *m = pn_ik_model_load(GGUF);
    pn_ik_state *s = m ? pn_ik_state_new(m, 4096) : NULL;
    const int V = m ? m->hp.vocab : 0;
    int n = 0, pos = 0, token;

    if (!s) {
        pn_ik_model_free(m);
        return -1;
    }
    for (int i = 0; i < n_prompt; i++) {
        token = i == 0 && first >= 0 ? first : prompt[i];
        if (pn_ik_step(m, s, token, logits + (size_t)pos * V) != 0)
            goto done;
        pos++;
    }
    while (n < NEW_TOKENS) {
        token = argmax(logits + (size_t)(pos - 1) * V, V);
        if (token == eos)
            break;
        ids[n++] = token;
        if (n == NEW_TOKENS || pn_ik_step(m, s, token, logits + (size_t)pos * V) != 0)
            break;
        pos++;
    }
done:
    *positions = pos;
    pn_ik_state_free(s);
    pn_ik_model_free(m);
    return n;
}

/* The engine's forward over the same ids: logits per position into `logits`; 0 or -1. */
static int engine_run(pn_model *model, const int *prompt, int n_prompt, const int *ids, int n_ids, float *logits) {
    pn_state *state = pn_state_new(model);
    const int V = model->config.n_vocab;
    int pos = 0, rc = 0;

    if (!state)
        return -1;
    for (int i = 0; i < n_prompt + n_ids && rc == 0; i++) {
        tm_tensor *t = model->forward(model, (uint32_t)(i < n_prompt ? prompt[i] : ids[i - n_prompt]), state);

        if (!t) {
            rc = -1;
            break;
        }
        memcpy(logits + (size_t)pos++ * V, tm_data_f32(t), (size_t)V * sizeof(float));
        tm_free(t);
    }
    rc |= state->pos != pos;
    pn_state_free(state);
    return rc;
}

static char *decode(pn_model *model, int *ids, int n) {
    char *raw = ft_decode(model->tokenizer, ids, n), *text = raw ? gpt2_bytes_decode(raw) : NULL;

    free(raw);
    return text;
}

int main(void) {
    pn_model *model;
    pn_state *state, *second;
    pn_sampling_params params;
    int *prompt, n_prompt = 0, ids[NEW_TOKENS], red_ids[NEW_TOKENS], n_ids, n_red, positions = 0, red_positions = 0;
    int eos;
    float *ref, *red, *got;
    size_t bytes;
    char *want, *red_text, *text;

    mkdir("build", 0755);
    mkdir(DIR, 0755);
    if (inkling2_tiny_write(GGUF, 0) != 0)
        return fprintf(stderr, "could not write %s\n", GGUF), 1;
    model = pn_load(GGUF);
    check(model != NULL, "pn_load opens the tiny inkling2_loop model");
    if (!model)
        return 1;
    check(model->config.arch == PN_ARCH_INKLING2 && model->config.n_vocab == IK_VOCAB &&
              model->config.n_layer == IK_N_LAYER && model->config.n_experts > 0,
          "arch PN_ARCH_INKLING2, config from the GGUF (vocab, layers, experts)");
    prompt = pn_bpe_encode(model->tokenizer, PROMPT, &n_prompt);
    check(prompt && n_prompt > 2 && n_prompt < MAX_IDS / 2, "prompt tokenized");
    if (!prompt)
        return 1;
    eos = ft_eos_id(model->tokenizer);
    bytes = (size_t)(n_prompt + NEW_TOKENS) * (size_t)IK_VOCAB * sizeof(float);
    ref = calloc(1, bytes), red = calloc(1, bytes), got = calloc(1, bytes);
    if (!ref || !red || !got)
        return 1;

    n_ids = reference_run(prompt, n_prompt, -1, eos, ref, ids, &positions);
    n_red = reference_run(prompt, n_prompt, (prompt[0] + 1) % IK_VOCAB, eos, red, red_ids, &red_positions);
    check(n_ids > 0 && n_red >= 0, "reference greedy run (and its red)");
    check(engine_run(model, prompt, n_prompt, ids, n_ids, got) == 0 &&
              memcmp(got, ref, (size_t)positions * IK_VOCAB * sizeof(float)) == 0,
          "GATE engine forward logits BYTE-IDENTICAL to pn_ik_step at every position");
    check(memcmp(got, red, (size_t)IK_VOCAB * sizeof(float)) != 0,
          "RED a different first token: the logits differ (the compare can fail)");

    params = pn_sampling_defaults();
    params.temperature = 0.0f;
    want = decode(model, ids, n_ids);
    red_text = decode(model, red_ids, n_red);
    state = pn_state_new(model);
    text = state ? pn_generate(model, state, PROMPT, NEW_TOKENS, &params) : NULL;
    printf("     greedy: \"%s\"\n", text ? text : "(null)");
    check(text && want && strcmp(text, want) == 0, "GATE pn_generate (temperature 0) = the reference's greedy text");
    check(want && red_text && strcmp(want, red_text) != 0, "RED the red's greedy text differs");
    free(text);
    pn_state_reset(state);
    text = state ? pn_generate(model, state, PROMPT, NEW_TOKENS, &params) : NULL;
    check(text && want && strcmp(text, want) == 0, "after pn_state_reset: the same text");
    free(text);
    second = pn_state_new(model);
    text = second ? pn_generate(model, second, PROMPT, NEW_TOKENS, &params) : NULL;
    check(text && want && strcmp(text, want) == 0, "a second state on the same model: the same text");
    free(text);

    pn_state_free(second);
    pn_state_free(state);
    free(want), free(red_text), free(prompt), free(ref), free(red), free(got);
    pn_model_free(model);
    printf("test_inkling2_engine: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
