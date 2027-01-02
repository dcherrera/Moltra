/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_prompt.c
 * @brief  ACE-Step prompt strings and FSQ maps: the caption and lyric prompts of the reference's request0 byte for
 *         byte (as its log prints them), the DiT-only instruction and N/A metas, instrumental handling, duration
 *         truncation; FSQ decode values at the corners and per level, encode(decode(c)) == c for all 64,000 codes,
 *         range checks and the LM token id mapping.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/acestep_fsq.h"
#include "../src/models/acestep_prompt.h"

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static void expect_str(char *got, const char *want, const char *what)
{
    CHECK(got && strcmp(got, want) == 0, "%s:\n--- got ---\n%s\n--- want ---\n%s", what, got ? got : "(null)", want);
    free(got);
}

static void test_request0(void)
{
    pn_ace_prompt_in in = {"An upbeat and anthemic pop-rock track driven by bright, slightly overdriven",
                           "# Lyric\n[Intro - Guitar Riff]\n[Verse 1]", "fr", "G major", "4", 83, 88.0, 1, NULL};
    expect_str(pn_ace_caption_prompt(&in),
               "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n"
               "An upbeat and anthemic pop-rock track driven by bright, slightly overdriven\n\n# Metas\n"
               "- bpm: 83\n- timesignature: 4\n- keyscale: G major\n- duration: 88 seconds\n<|endoftext|>\n",
               "request0 caption");
    expect_str(pn_ace_lyric_prompt(&in),
               "# Languages\nfr\n\n# Lyric\n# Lyric\n[Intro - Guitar Riff]\n[Verse 1]<|endoftext|>",
               "request0 lyrics (header kept twice)");
}

static void test_ditonly_and_instrumental(void)
{
    pn_ace_prompt_in in = {"Calm ambient", NULL, "en", NULL, "", 0, 10.9, 0, NULL};
    expect_str(pn_ace_caption_prompt(&in),
               "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n"
               "Calm ambient\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
               "- duration: 10 seconds\n<|endoftext|>\n",
               "DiT-only caption, N/A metas, duration truncated");
    expect_str(pn_ace_lyric_prompt(&in), "# Languages\nunknown\n\n# Lyric\n[Instrumental]<|endoftext|>",
               "no lyrics -> instrumental");
    in.lyrics = "[Instrumental]";
    expect_str(pn_ace_lyric_prompt(&in), "# Languages\nunknown\n\n# Lyric\n[Instrumental]<|endoftext|>",
               "[Instrumental] forces language unknown");
    in.lyrics = "la la";
    in.language = NULL;
    expect_str(pn_ace_lyric_prompt(&in), "# Languages\nunknown\n\n# Lyric\nla la<|endoftext|>", "default language");
    in.caption = NULL;
    CHECK(pn_ace_caption_prompt(&in) == NULL, "no caption -> NULL");
}

static void test_fsq(void)
{
    float v[PN_ACE_FSQ_DIMS];
    CHECK(pn_ace_fsq_decode(0, v) == 0 && v[0] == -1.0f && v[5] == -1.0f, "code 0 -> all -1");
    CHECK(pn_ace_fsq_decode(63999, v) == 0 && v[0] == 1.0f && v[3] == 1.0f && v[5] == 1.0f, "code 63999 -> all 1");
    CHECK(pn_ace_fsq_decode(1, v) == 0 && v[0] == -0.714285731f && v[1] == -1.0f,
          "code 1: first digit, L=8 step 2/7");
    CHECK(pn_ace_fsq_decode(8 * 8 * 8, v) == 0 && v[2] == -1.0f && v[3] == -0.5f && v[4] == -1.0f,
          "code 512: fourth digit, L=5 step 0.5");
    /* every L=8 level exactly as the reference's f32 d / 3.5 - 1 (not symmetric in the last ulp) */
    static const float want8[8] = {-1.0f, -0.714285731f, -0.428571403f, -0.142857134f,
                                   0.142857194f, 0.428571463f, 0.714285731f, 1.0f};
    int lv_bad = 0;
    for (int d = 0; d < 8; d++)
        lv_bad += pn_ace_fsq_decode(d, v) != 0 || v[0] != want8[d];
    CHECK(lv_bad == 0, "L=8 level values (%d wrong)", lv_bad);
    CHECK(pn_ace_fsq_decode(-1, v) == -1 && pn_ace_fsq_decode(64000, v) == -1, "range");
    int bad = 0;
    for (int c = 0; c < PN_ACE_FSQ_CODES; c++) {
        pn_ace_fsq_decode(c, v);
        bad += pn_ace_fsq_encode(v) != c;
    }
    CHECK(bad == 0, "encode(decode(c)) != c for %d codes", bad);
    CHECK(pn_ace_code_of_token(151669) == 0 && pn_ace_code_of_token(215668) == 63999, "token -> code");
    CHECK(pn_ace_code_of_token(215669) == -1 && pn_ace_code_of_token(151645) == -1, "non-code tokens");
}

int main(void)
{
    test_request0();
    test_ditonly_and_instrumental();
    test_fsq();
    if (failures) {
        printf("test_acestep_prompt: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_prompt: all passed\n");
    return 0;
}
