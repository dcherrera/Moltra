/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_song.c
 * @brief  `moltra music --request` without a model: an acestep.cpp request's fields land in the song request; its
 *         audio_codes are read in order and turn the plan off (even with "thinking": true); a bad, empty or
 *         out-of-range code and an unknown dcw_mode are refused; dcw_mode / dcw_scaler / dcw_high_scaler set the
 *         sampler's correction, and a request without them keeps the default.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/acestep_song.h"
#include "../src/serve/json_reader.h"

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

/* Read `json` into a fresh request; the return of the reader. j is freed by the caller (strings point into it). */
static int read_json(const char *json, jr_value **j, pn_acestep_song_req *r, int **codes)
{
    pn_acestep_song_defaults(r);
    *j = jr_parse(json);
    return pn_acestep_song_req_read(*j, r, codes);
}

static void test_fields(void)
{
    jr_value *j;
    pn_acestep_song_req r;
    int *codes;
    const int rc = read_json("{\"caption\":\"pop\",\"lyrics\":\"la\",\"vocal_language\":\"en\",\"keyscale\":\"C major\","
                             "\"timesignature\":\"4\",\"duration\":30.0,\"bpm\":120,\"seed\":7,\"thinking\":true,"
                             "\"inference_steps\":6,\"shift\":2.5}",
                             &j, &r, &codes);
    CHECK(rc == 0 && codes == NULL && r.codes == NULL && r.n_codes == 0, "rc %d codes %p", rc, (void *)codes);
    CHECK(r.plan == 1, "a request with thinking and no codes does not plan");
    CHECK(strcmp(r.prompt.caption, "pop") == 0 && strcmp(r.prompt.lyrics, "la") == 0 &&
              strcmp(r.prompt.language, "en") == 0 && strcmp(r.prompt.key, "C major") == 0 &&
              strcmp(r.prompt.time_sig, "4") == 0,
          "strings");
    CHECK(r.prompt.duration_s == 30.0 && r.prompt.bpm == 120, "duration %g bpm %d", r.prompt.duration_s, r.prompt.bpm);
    CHECK(r.lm.seed == 7 && r.sample.seed == 7, "seed %llu / %llu", (unsigned long long)r.lm.seed,
          (unsigned long long)r.sample.seed);
    CHECK(r.sample.steps == 6 && r.sample.shift == 2.5f, "steps %d shift %g", r.sample.steps, r.sample.shift);
    pn_ace_sample_opts d;
    pn_ace_sample_defaults(&d);
    CHECK(r.sample.dcw.mode == d.dcw.mode && r.sample.dcw.scaler == d.dcw.scaler &&
              r.sample.dcw.high_scaler == d.dcw.high_scaler,
          "no DCW fields changed the DCW (mode %d)", (int)r.sample.dcw.mode);
    jr_free(j);
    CHECK(pn_acestep_song_req_read(NULL, &r, &codes) == -1 && codes == NULL, "NULL request");
    j = jr_parse("[1,2]");
    CHECK(pn_acestep_song_req_read(j, &r, &codes) == -1, "an array is a request");
    jr_free(j);
}

static void test_codes(void)
{
    jr_value *j;
    pn_acestep_song_req r;
    int *codes;
    int rc = read_json("{\"caption\":\"pop\",\"thinking\":true,\"audio_codes\":\"17871,0,63999,301\"}", &j, &r, &codes);
    CHECK(rc == 0 && codes && r.codes == codes && r.n_codes == 4, "rc %d n %d", rc, r.n_codes);
    CHECK(codes && codes[0] == 17871 && codes[1] == 0 && codes[2] == 63999 && codes[3] == 301, "codes out of order");
    CHECK(r.plan == 0, "given codes still plan (thinking true)");
    free(codes);
    jr_free(j);

    rc = read_json("{\"caption\":\"pop\",\"audio_codes\":\"\"}", &j, &r, &codes);
    CHECK(rc == 0 && codes == NULL && r.codes == NULL && r.plan == 1, "an empty audio_codes counts as codes");
    jr_free(j);

    static const char *const bad[] = { "1,,2", "1,2,", "64000", "-1", "1;2", "x", "1,2x" };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char json[128];
        snprintf(json, sizeof(json), "{\"caption\":\"pop\",\"audio_codes\":\"%s\"}", bad[i]);
        rc = read_json(json, &j, &r, &codes);
        CHECK(rc == -1 && codes == NULL && r.codes == NULL, "bad codes [%s] read (rc %d)", bad[i], rc);
        jr_free(j);
    }
}

static void test_dcw(void)
{
    jr_value *j;
    pn_acestep_song_req r;
    int *codes;
    int rc = read_json("{\"caption\":\"pop\",\"dcw_mode\":\"off\"}", &j, &r, &codes);
    CHECK(rc == 0 && r.sample.dcw.mode == PN_ACE_DCW_OFF, "dcw_mode off: rc %d mode %d", rc, (int)r.sample.dcw.mode);
    jr_free(j);
    rc = read_json("{\"caption\":\"pop\",\"dcw_mode\":\"pix\",\"dcw_scaler\":0.25,\"dcw_high_scaler\":0.5}", &j, &r,
                   &codes);
    CHECK(rc == 0 && r.sample.dcw.mode == PN_ACE_DCW_PIX && r.sample.dcw.scaler == 0.25f &&
              r.sample.dcw.high_scaler == 0.5f,
          "dcw pix 0.25 / 0.5: mode %d %g / %g", (int)r.sample.dcw.mode, r.sample.dcw.scaler, r.sample.dcw.high_scaler);
    jr_free(j);
    rc = read_json("{\"caption\":\"pop\",\"dcw_mode\":\"triple\",\"audio_codes\":\"1\"}", &j, &r, &codes);
    CHECK(rc == -1 && codes == NULL, "an unknown dcw_mode read (rc %d)", rc);
    jr_free(j);

    static const struct {
        const char *name;
        pn_ace_dcw_mode mode;
    } names[] = { { "off", PN_ACE_DCW_OFF },
                  { "low", PN_ACE_DCW_LOW },
                  { "high", PN_ACE_DCW_HIGH },
                  { "double", PN_ACE_DCW_DOUBLE },
                  { "pix", PN_ACE_DCW_PIX } };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        pn_ace_dcw_mode m = (pn_ace_dcw_mode)-1;
        CHECK(pn_acestep_dcw_mode_parse(names[i].name, &m) == 0 && m == names[i].mode, "%s -> %d", names[i].name,
              (int)m);
    }
    pn_ace_dcw_mode m = PN_ACE_DCW_LOW;
    CHECK(pn_acestep_dcw_mode_parse("Double", &m) == -1 && pn_acestep_dcw_mode_parse(NULL, &m) == -1 &&
              m == PN_ACE_DCW_LOW,
          "a bad name parsed");
}

int main(void)
{
    test_fields();
    test_codes();
    test_dcw();
    if (failures) {
        printf("test_acestep_song: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_song: ok\n");
    return 0;
}
