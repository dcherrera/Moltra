/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_engine.c
 * @brief  The ACE-Step engine glue without a model: a directory with the DiT part is a music model directory (a file,
 *         an empty part or another directory is not); a PN_ARCH_ACESTEP model reports PN_CAP_MUSIC and its status
 *         arch; pn_music_generate refuses other models and every out-of-range field with a reason before touching
 *         the weights; pn_open on a directory without its parts fails with the reason; the serve backend's is_music,
 *         refusal mapping and its WAV / FLAC / MP3 encodings.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/acestep_backend.h"
#include "../src/models/acestep_engine.h"
#include "../src/serve/music_request.h"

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

static void put(const char *path, const char *text)
{
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static void test_dir_detect(const char *dir)
{
    char d[256], p[320];
    snprintf(d, sizeof(d), "%s/model", dir);
    mkdir(d, 0755);
    CHECK(!pn_acestep_is_model_dir(d), "an empty directory is a music model");
    snprintf(p, sizeof(p), "%s/acestep-v15-turbo.gguf", d);
    put(p, "");
    CHECK(!pn_acestep_is_model_dir(d), "an empty DiT part counts");
    put(p, "x");
    CHECK(pn_acestep_is_model_dir(d), "a directory with the DiT part is not detected");
    CHECK(!pn_acestep_is_model_dir(p), "a file is a music model directory");
    snprintf(d, sizeof(d), "%s/ingot", dir);
    mkdir(d, 0755);
    snprintf(p, sizeof(p), "%s/acestep-v15-turbo.gguf.ingot", d);
    put(p, "x");
    CHECK(pn_acestep_is_model_dir(d), "the kept .ingot alone is not detected");
    CHECK(!pn_acestep_is_model_dir(NULL), "NULL");
}

static int ran;
static int count(const char *stage, int done, int total, void *user)
{
    (void)stage, (void)done, (void)total, (void)user;
    return ++ran, 0;
}

static void test_generate_refusals(void)
{
    pn_model fake;
    memset(&fake, 0, sizeof(fake));
    fake.config.arch = PN_ARCH_ACESTEP;
    fake.weights = NULL;  /* the checks come before the weights */
    CHECK(pn_model_caps(&fake) == PN_CAP_MUSIC, "caps %u", pn_model_caps(&fake));
    /* its own bit: an image or chat backend must never take a song model */
    CHECK((PN_CAP_MUSIC & (PN_CAP_CHAT | PN_CAP_EMBED | PN_CAP_TRANSCRIBE | PN_CAP_SPEECH | PN_CAP_IMAGE |
                           PN_CAP_INTERPOLATE)) == 0, "PN_CAP_MUSIC %u shares a bit", PN_CAP_MUSIC);
    pn_model_status st;
    CHECK(pn_model_status_get(&fake, &st) == 0 && strcmp(st.arch, "acestep") == 0, "status arch %s", st.arch);
    fake.weights = &fake;  /* any non-NULL: still refused on the fields, before it is read */
    pn_music_result out;
    char err[128];
    const pn_music_req ok = { .prompt = "a song", .duration_s = 30, .bpm = 120, .time_sig = 4, .seed = 1, .plan = 1,
                              .steps = 8, .shift = 3.0 };
    struct {
        pn_music_req q;
        const char *why;
    } bad[] = {
        { { .duration_s = 30, .plan = 1 }, "prompt" },
        { { .prompt = "", .duration_s = 30, .plan = 1 }, "prompt" },
        { { .prompt = "x", .duration_s = 9.9, .plan = 1 }, "duration" },
        { { .prompt = "x", .duration_s = 600.5, .plan = 1 }, "duration" },
        { { .prompt = "x", .bpm = 29, .plan = 1 }, "bpm" },
        { { .prompt = "x", .bpm = 301, .plan = 1 }, "bpm" },
        { { .prompt = "x", .time_sig = 5, .plan = 1 }, "time_sig" },
        { { .prompt = "x", .plan = 1, .steps = 21 }, "steps" },
        { { .prompt = "x", .plan = 1, .shift = -1 }, "steps" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        const int rc = pn_music_generate(&fake, &bad[i].q, count, NULL, &out, err, sizeof(err));
        CHECK(rc == PN_MUSIC_GEN_INVALID && strstr(err, bad[i].why), "case %zu: rc %d err [%s]", i, rc, err);
    }
    CHECK(ran == 0, "progress ran on a refused request");
    pn_model chat;
    memset(&chat, 0, sizeof(chat));
    chat.config.arch = PN_ARCH_QWEN3;
    CHECK(pn_music_generate(&chat, &ok, NULL, NULL, &out, err, sizeof(err)) == PN_MUSIC_GEN_INVALID &&
          strstr(err, "music"), "a chat model made music: [%s]", err);
    CHECK(pn_model_caps(&chat) != PN_CAP_MUSIC, "a chat model has the music cap");
    CHECK(pn_music_generate(NULL, &ok, NULL, NULL, &out, err, sizeof(err)) == PN_MUSIC_GEN_INVALID, "NULL model");
    pn_music_result_free(NULL);
}

/* Edit tasks: an unknown task, a missing source, a strength out of range, an extend that does not extend. */
static void test_task_refusals(void)
{
    pn_model fake;
    memset(&fake, 0, sizeof(fake));
    fake.config.arch = PN_ARCH_ACESTEP;
    fake.weights = &fake;  /* refused before it is read */
    static const float pcm[2 * 480] = { 0 };
    pn_music_req q[4];
    const char *why[4] = { "task", "source", "strength", "extend" };
    for (int i = 0; i < 4; i++) {
        memset(&q[i], 0, sizeof(q[i]));
        q[i].prompt = "x", q[i].src_pcm = pcm, q[i].src_n = 480;
    }
    q[0].task = "remix";
    q[1].task = "cover", q[1].src_pcm = NULL;
    q[2].task = "cover", q[2].strength = 1.5;
    q[3].task = "extend", q[3].duration_s = 0;  /* no length past the 10 ms source */
    pn_music_result out;
    char err[128];
    for (int i = 0; i < 4; i++) {
        const int rc = pn_music_generate(&fake, &q[i], NULL, NULL, &out, err, sizeof(err));
        CHECK(rc == PN_MUSIC_GEN_INVALID && strstr(err, why[i]), "task case %d: rc %d [%s]", i, rc, err);
    }
}

static void test_bad_dir_load(const char *dir)
{
    char d[256], p[320], err[256] = "";
    snprintf(d, sizeof(d), "%s/model", dir);  /* the DiT part only (it holds "x") */
    pn_model *m = pn_open(d, NULL, err, sizeof(err));
    CHECK(m == NULL && strstr(err, "is missing"), "a directory without its parts: err [%s]", err);
    if (m)
        pn_model_free(m);
    snprintf(p, sizeof(p), "%s/model/acestep-v15-turbo.gguf", dir);
    remove(p);
}

/* The serve backend: is_music, refusals mapped to 400, the three encodings and an unknown one. */
static void test_backend(void)
{
    const pn_music_backend *be = pn_acestep_music_backend();
    pn_model ace, chat;
    memset(&ace, 0, sizeof(ace));
    memset(&chat, 0, sizeof(chat));
    ace.config.arch = PN_ARCH_ACESTEP;
    chat.config.arch = PN_ARCH_QWEN3;
    CHECK(be && be->is_music(&ace) && !be->is_music(&chat), "is_music");
    CHECK(be->lyric_tokens(&ace, "la la") == -1, "lyric tokens without a loaded model");
    pn_music_gen_opts o;
    memset(&o, 0, sizeof(o));
    o.prompt = "x", o.bpm = 500, o.plan = 1;
    pn_music_gen_result r;
    char err[128] = "";
    CHECK(be->generate(&ace, NULL, &o, NULL, NULL, &r, err, sizeof(err)) == PN_MUSIC_EINVALID && strstr(err, "bpm"),
          "a bad bpm: [%s]", err);
    enum { N = 4800 };
    static float pcm[N * 2];
    for (int i = 0; i < N * 2; i++)
        pcm[i] = 0.5f * (float)((i * 37) % 200 - 100) / 100.0f;
    pn_music_gen_result s;
    memset(&s, 0, sizeof(s));
    s.pcm = pcm, s.n_frames = N, s.channels = 2, s.rate = 48000;
    unsigned char *b = NULL;
    size_t n = 0;
    CHECK(be->encode(&s, PN_MU_FMT_WAV, &b, &n, err, sizeof(err)) == PN_MUSIC_OK && n == 44 + (size_t)N * 4 &&
          memcmp(b, "RIFF", 4) == 0, "wav: %zu bytes", n);
    free(b), b = NULL;
    CHECK(be->encode(&s, PN_MU_FMT_FLAC, &b, &n, err, sizeof(err)) == PN_MUSIC_OK && n > 42 && memcmp(b, "fLaC", 4) == 0,
          "flac");
    free(b), b = NULL;
    CHECK(be->encode(&s, PN_MU_FMT_MP3, &b, &n, err, sizeof(err)) == PN_MUSIC_OK && n > 100 && b[0] == 0xff &&
          (b[1] & 0xe0) == 0xe0, "mp3 (frame sync)");
    free(b), b = NULL;
    CHECK(be->encode(&s, 9, &b, &n, err, sizeof(err)) == PN_MUSIC_EFORMAT && b == NULL, "an unknown format encoded");
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);  /* a crash keeps what was printed */
    const char *dir = "build/test_acestep_engine";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    remove("build/test_acestep_engine/model/acestep-v15-turbo.gguf");  /* a crashed run's leftovers */
    remove("build/test_acestep_engine/ingot/acestep-v15-turbo.gguf.ingot");
    test_dir_detect(dir);
    test_generate_refusals();
    test_task_refusals();
    test_backend();
    test_bad_dir_load(dir);
    if (failures) {
        printf("test_acestep_engine: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_engine: all passed\n");
    return 0;
}
