/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_g2p_en.c
 * @brief  English G2P without the model: a tiny lexicon GGUF written here; lexicon words,
 *         the letter-to-sound rules (including a left context the 1985 code never checked),
 *         spelling, a dropped word, and the espeak-ng path through a fake library
 *         (tests/fake_espeak.c, PN_ESPEAK_LIB). Out-of-vocabulary counts checked on each.
 *         A lexicon that is not string arrays is refused (it used to read unset lengths).
 *         Run from the repo root (writes build/tests-out/).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "audio_check.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/text/g2p_en.h"
#include "../src/text/g2p_internal.h"

#define GGUF_PATH "build/tests-out/g2p_test.gguf"

/* strcmp order: the lookup is a binary search. */
static const char *gold_w[] = { "K", "O", "R", "cat", "the" };
static const char *gold_p[] = { ("k\xCB\x88" "A"), "\xCB\x88O", "\xCB\x88\xC9\x91\xC9\xB9", "k\xCB\x88\xC3\xA6t",
                                "\xC3\xB0\xC9\x99" };
static const char *silver_w[] = { "dog" };
static const char *silver_p[] = { "d\xCB\x88\xC9\x94\xC9\xA1" };

static int write_gguf(void)
{
    ft_gguf_kv_buffer kv = { 0 };
    int rc;

    mkdir("build", 0755);
    mkdir("build/tests-out", 0755);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_gold.words", gold_w, 5);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_gold.prons", gold_p, 5);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_silver.words", silver_w, 1);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_silver.prons", silver_p, 1);
    rc = kv.failed ? -1 : ft_gguf_write_file(GGUF_PATH, kv.bytes, kv.used, kv.count, NULL, 0, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

/* A lexicon whose words are numbers, not strings: the load refuses it by name. */
static void expect_bad_lexicon(void)
{
    const char *bad_path = "build/tests-out/g2p_bad_lexicon.gguf";
    const int32_t nums[5] = { 1, 2, 3, 4, 5 };
    ft_gguf_kv_buffer kv = { 0 };
    char err[256] = "";
    pn_g2p *g;

    pn_gguf_kv_add_arr(&kv, "g2p.us_gold.words", GGUF_TYPE_INT32, nums, 5);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_gold.prons", gold_p, 5);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_silver.words", silver_w, 1);
    pn_gguf_kv_add_arr_str(&kv, "g2p.us_silver.prons", silver_p, 1);
    CHECK(!kv.failed && ft_gguf_write_file(bad_path, kv.bytes, kv.used, kv.count, NULL, 0, 32) == 0,
          "write %s", bad_path);
    ft_gguf_kv_free(&kv);
    g = pn_g2p_load(bad_path, 0, PN_G2P_FALLBACK_RULES, err, sizeof(err));
    CHECK(!g && strstr(err, "us_gold lexicon is not two string arrays"), "number lexicon: got %s, err \"%s\"",
          g ? "a g2p" : "NULL", err);
    pn_g2p_free(g);
}

static void expect(pn_g2p_fallback fb, const char *text, const char *want, int oov, int espeak)
{
    char err[256] = "";
    pn_g2p *g = pn_g2p_load(GGUF_PATH, 0, fb, err, sizeof(err));
    pn_g2p_stats st = { 0 };
    char *ps;

    CHECK(g, "load: %s", err);
    if (!g)
        return;
    ps = pn_g2p_phonemize(g, text, &st);
    CHECK(ps && strcmp(ps, want) == 0, "fallback %d, \"%s\": got \"%s\", want \"%s\"", (int)fb, text,
          ps ? ps : "(null)", want);
    CHECK(st.oov_words == oov && st.espeak_words == espeak, "fallback %d, \"%s\": oov %d espeak %d, want %d %d",
          (int)fb, text, st.oov_words, st.espeak_words, oov, espeak);
    free(ps);
    pn_g2p_free(g);
}

static void expect_nrl(const char *word, const char *want)
{
    char *ps = g2p_nrl_word(word);

    CHECK(ps && strcmp(ps, want) == 0, "rules \"%s\": got \"%s\", want \"%s\"", word, ps ? ps : "(null)", want);
    free(ps);
}

int main(int argc, char **argv)
{
    const char *fake = argc > 1 ? argv[1] : "build/tests-out/fake_espeak.so";

    CHECK(write_gguf() == 0, "write %s", GGUF_PATH);

    /* letter-to-sound rules on their own */
    expect_nrl("cat", "k\xCB\x88\xC3\xA6t");
    expect_nrl("Kokoro", "k\xCB\x88\xC9\x91k\xC9\x94\xC9\xB9O");
    /* " :" ANY needs the word start: "company" must not read "-pEHnIY" */
    expect_nrl("company", "k\xCB\x88\xC9\x91mp\xC3\xA6n\xC9\xAA");
    expect_nrl("her", "h\xCB\x88\xC9\x9C\xC9\xB9");          /* ER stressed */
    expect_nrl("view", "vj\xCB\x88u");                         /* the "YUw" fix */
    CHECK(g2p_nrl_word("123") == NULL, "no letters -> NULL");
    expect_bad_lexicon();

    /* lexicon (gold, silver) words are not out of vocabulary */
    expect(PN_G2P_FALLBACK_RULES, "the cat", "\xC3\xB0\xC9\x99 k\xCB\x88\xC3\xA6t", 0, 0);
    expect(PN_G2P_FALLBACK_RULES, "dog", "d\xCB\x88\xC9\x94\xC9\xA1", 0, 0);
    /* out of vocabulary: rules, spelling, dropped */
    expect(PN_G2P_FALLBACK_RULES, "Kokoro", "k\xCB\x88\xC9\x91k\xC9\x94\xC9\xB9O", 1, 0);
    expect(PN_G2P_FALLBACK_SPELL, "Kokoro", ("k\xCB\x8C" "A\xCB\x8CO" "k\xCB\x8C" "A\xCB\x8CO\xCB\x8C\xC9\x91\xC9\xB9\xCB\x88O"), 1, 0);
    expect(PN_G2P_FALLBACK_NONE, "Kokoro", "", 1, 0);

    /* espeak-ng through the fake library: its IPA mapped to misaki symbols */
    setenv("PN_ESPEAK_LIB", fake, 1);
    expect(PN_G2P_FALLBACK_AUTO, "Kokoro", "k\xCB\x88Ok\xC9\x99\xC9\xB9O", 1, 1);
    expect(PN_G2P_FALLBACK_AUTO, "the cat", "\xC3\xB0\xC9\x99 k\xCB\x88\xC3\xA6t", 0, 0);
    /* a library that cannot load: AUTO falls back to the rules */
    setenv("PN_ESPEAK_LIB", "build/tests-out/no_such_espeak.so", 1);
    expect(PN_G2P_FALLBACK_AUTO, "Kokoro", "k\xCB\x88\xC9\x91k\xC9\x94\xC9\xB9O", 1, 0);

    if (g_failed)
        fprintf(stderr, "test_g2p_en: %d FAILED\n", g_failed);
    else
        printf("test_g2p_en: ok\n");
    return g_failed ? 1 : 0;
}
