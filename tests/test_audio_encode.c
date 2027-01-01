/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_encode.c
 * @brief  WAV / raw PCM / FLAC out: format names, header fields, sample-exact read-back by our
 *         own readers (FLAC via the independent test decoder: CRCs and STREAMINFO MD5), streaming
 *         equals whole-buffer, mono/stereo at 24/44.1/48 kHz; a stereo FLAC on two threads writes the bytes one
 *         thread does (red: FLAC_RED=1, the thread searches the first channel); the ranked predictor search within 2 %
 *         of the exhaustive one's bytes (red: FLAC_RED=2, the estimate 0); `flac -t` when installed.
 *
 * Files for the external check go to build/tests-out/ (run from the repo root).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/audio_encode.h"

#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "audio_check.h"
#include "audio_flac_read.h"

static float *make_signal(size_t frames, int channels, int rate, uint64_t seed)
{
    float *x = malloc(sizeof(float) * frames * (size_t)channels);

    for (size_t i = 0; i < frames; i++) {
        for (int c = 0; c < channels; c++) {
            double t = (double)i / rate;
            double v = 0.5 * sin(2 * M_PI * (220.0 + 110.0 * c) * t) +
                       0.2 * sin(2 * M_PI * 1375.0 * t + c) + 0.01 * check_rand_f(&seed);
            x[i * (size_t)channels + (size_t)c] = (float)v;
        }
    }
    return x;
}

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void check_names(void)
{
    pn_audio_fmt f;

    CHECK(pn_audio_fmt_parse("mp3", &f) == 0 && f == PN_AUDIO_MP3, "mp3");
    CHECK(pn_audio_fmt_parse("flac", &f) == 0 && f == PN_AUDIO_FLAC, "flac");
    CHECK(pn_audio_fmt_parse("pcm", &f) == 0 && f == PN_AUDIO_PCM, "pcm");
    CHECK(pn_audio_fmt_parse("opus", &f) == PN_AUDIO_ERR_UNSUPPORTED, "opus refused as unsupported");
    CHECK(pn_audio_fmt_parse("aac", &f) == PN_AUDIO_ERR_UNSUPPORTED, "aac refused as unsupported");
    CHECK(pn_audio_fmt_parse("ogg", &f) == PN_AUDIO_ERR_ARG, "unknown name");
    CHECK(strcmp(pn_audio_fmt_mime(PN_AUDIO_MP3), "audio/mpeg") == 0, "mp3 mime");
}

static void check_wav(int channels, int rate, int bits)
{
    size_t frames = 3001;
    float *x = make_signal(frames, channels, rate, 11);
    pn_audio_enc_opts opts = { .bits = bits };
    pn_bytes out = { 0 };
    int bytes = bits / 8, worst = 0;

    CHECK(pn_audio_encode(x, frames, channels, rate, PN_AUDIO_WAV, &opts, &out) == 0, "wav encode");
    CHECK(out.len == 44 + (bits == 32 ? 2 : 0) + frames * (size_t)channels * (size_t)bytes,
          "wav length %zu", out.len);
    CHECK(memcmp(out.data, "RIFF", 4) == 0 && le32(out.data + 4) == out.len - 8, "riff size");
    CHECK(le32(out.data + 24) == (uint32_t)rate, "rate field");
    CHECK(out.data[22] == channels && out.data[34] == bits, "channels / bits fields");
    CHECK(out.data[20] == (bits == 32 ? 3 : 1), "format tag");
    {
        size_t data_at = bits == 32 ? 46 : 44;
        CHECK(le32(out.data + data_at - 4) == out.len - data_at, "data size");
        for (size_t i = 0; i < frames * (size_t)channels; i++) {
            const uint8_t *p = out.data + data_at + i * (size_t)bytes;
            if (bits == 32) {
                float v;
                memcpy(&v, p, 4);
                if (v != x[i])
                    worst = 1;
            } else {
                int32_t v = (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 |
                                      (bits == 24 ? (uint32_t)p[2] << 16 : 0));
                v = bits == 16 ? (int16_t)v : (v << 8) >> 8;
                if (v != pn_audio_quantize(x[i], bits))
                    worst = 1;
            }
        }
    }
    CHECK(!worst, "wav samples read back (%d ch, %d bit)", channels, bits);
    pn_bytes_free(&out);
    free(x);
}

static void check_quantize(void)
{
    pn_md5 ctx;
    uint8_t d[16];
    static const uint8_t abc[16] = { 0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0,
                                     0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1, 0x7f, 0x72 };

    pn_md5_init(&ctx);
    pn_md5_update(&ctx, "abc", 3);
    pn_md5_final(&ctx, d);
    CHECK(memcmp(d, abc, 16) == 0, "md5(abc) RFC 1321 vector");
    CHECK(pn_audio_quantize(1.0f, 16) == 32767 && pn_audio_quantize(-1.0f, 16) == -32767, "full scale");
    CHECK(pn_audio_quantize(2.0f, 16) == 32767 && pn_audio_quantize(-3.0f, 16) == -32768, "clip");
    CHECK(pn_audio_quantize(0.6f / 32767.0f, 16) == 1 && pn_audio_quantize(-0.6f / 32767.0f, 16) == -1 &&
          pn_audio_quantize(0.4f / 32767.0f, 16) == 0, "round to nearest");
    CHECK(pn_audio_quantize(0.25f, 24) == 2097152, "24-bit");
}

static void check_stream_equals_whole(pn_audio_fmt fmt, int channels, int rate, int bits)
{
    size_t frames = 9000, pos = 0, step = 777;
    float *x = make_signal(frames, channels, rate, 5);
    pn_audio_enc_opts opts = { .bits = bits };
    pn_bytes whole = { 0 }, stream = { 0 };
    pn_audio_encoder *enc = pn_audio_encoder_begin(fmt, channels, rate, &opts, NULL);
    size_t skip = fmt == PN_AUDIO_FLAC ? 42 : (fmt == PN_AUDIO_WAV ? 44 : 0);

    CHECK(enc != NULL, "begin %s", pn_audio_fmt_name(fmt));
    for (; pos < frames; pos += step)
        pn_audio_encoder_push(enc, x + pos * (size_t)channels, pos + step > frames ? frames - pos : step,
                              &stream);
    CHECK(pn_audio_encoder_end(enc, &stream) == 0, "end");
    pn_audio_encode(x, frames, channels, rate, fmt, &opts, &whole);
    CHECK(stream.len == whole.len, "%s stream %zu vs whole %zu", pn_audio_fmt_name(fmt), stream.len,
          whole.len);
    CHECK(stream.len == whole.len && memcmp(stream.data + skip, whole.data + skip, whole.len - skip) == 0,
          "%s stream body equals whole body", pn_audio_fmt_name(fmt));
    if (fmt == PN_AUDIO_WAV)
        CHECK(le32(stream.data + 4) == 0xFFFFFFFFu && le32(stream.data + 40) == 0xFFFFFFFFu,
              "streamed wav sizes are 0xFFFFFFFF");
    if (fmt == PN_AUDIO_FLAC) {
        flr_stream s;
        CHECK(flr_decode(stream.data, stream.len, &s) == 0, "streamed flac decodes: %s", s.why);
        CHECK(s.total == 0 && s.frames == frames, "streamed flac: total unknown, all frames");
        free(s.samples);
    }
    pn_bytes_free(&stream);
    pn_bytes_free(&whole);
    free(x);
}

static void external_flac_check(const pn_bytes *b, const char *name)
{
    char path[256], cmd[512];
    FILE *fp;

    if (system("command -v flac >/dev/null 2>&1") != 0)
        return;
    mkdir("build", 0755);
    mkdir("build/tests-out", 0755);
    snprintf(path, sizeof(path), "build/tests-out/%s.flac", name);
    fp = fopen(path, "wb");
    if (!fp)
        return;
    fwrite(b->data, 1, b->len, fp);
    fclose(fp);
    snprintf(cmd, sizeof(cmd), "flac -t -s '%s'", path);
    CHECK(system(cmd) == 0, "reference flac -t accepts %s", path);
}

static void check_flac(const char *name, int channels, int rate, int bits, size_t frames, int kind)
{
    float *x = kind == 0 ? make_signal(frames, channels, rate, 7) : calloc(frames * (size_t)channels, 4);
    pn_audio_enc_opts opts = { .bits = bits };
    pn_bytes out = { 0 };
    flr_stream s;
    int mismatch = 0;
    uint64_t seed = 99;

    if (kind == 2)
        for (size_t i = 0; i < frames * (size_t)channels; i++)
            x[i] = check_rand_f(&seed);
    CHECK(pn_audio_encode(x, frames, channels, rate, PN_AUDIO_FLAC, &opts, &out) == 0, "flac encode");
    CHECK(flr_decode(out.data, out.len, &s) == 0, "%s decodes: %s", name, s.why);
    CHECK(s.rate == rate && s.channels == channels && s.bits == bits && s.total == frames,
          "%s streaminfo", name);
    for (size_t i = 0; i < s.frames * (size_t)channels && i < frames * (size_t)channels; i++)
        if (s.samples[i] != pn_audio_quantize(x[i], bits))
            mismatch++;
    CHECK(s.frames == frames && mismatch == 0, "%s lossless (%d mismatches)", name, mismatch);
    if (kind == 0 && bits == 16 && frames >= 4096)
        CHECK(out.len < frames * (size_t)channels * (size_t)(bits / 8) * 7 / 10,
              "%s compresses a tonal signal (%zu bytes)", name, out.len);
    if (kind == 1)
        CHECK(out.len < 200, "%s silence is constant subframes (%zu bytes)", name, out.len);
    external_flac_check(&out, name);
    free(s.samples);
    pn_bytes_free(&out);
    free(x);
}

/* A stereo FLAC searched on two threads: the same bytes as on one. */
static void check_flac_threads(void)
{
    const size_t frames = 48000;
    float *x = make_signal(frames, 2, 48000, 7);
    pn_audio_enc_opts opts = { .bits = 16 };
    pn_bytes two = { 0 }, one = { 0 };
    CHECK(x && pn_audio_encode(x, frames, 2, 48000, PN_AUDIO_FLAC, &opts, &two) == 0, "flac on two threads");
    pn_flac_set_threads(1);
    CHECK(x && pn_audio_encode(x, frames, 2, 48000, PN_AUDIO_FLAC, &opts, &one) == 0, "flac on one thread");
    pn_flac_set_threads(2);
    CHECK(two.len == one.len && memcmp(two.data, one.data, one.len) == 0,
          "two threads wrote other bytes than one (%zu vs %zu)", two.len, one.len);
    pn_bytes_free(&two);
    pn_bytes_free(&one);
    free(x);
}

/* The ranked search against the exhaustive one: within 2 % of its bytes on a tonal and a noisy stereo signal, both
 * lossless (the reader checks every sample of the ranked one in check_flac). */
static void check_flac_search(void)
{
    const size_t frames = 96000;
    for (int kind = 0; kind < 2; kind++) {
        float *x = make_signal(frames, 2, 48000, 11 + (uint64_t)kind);
        uint64_t seed = 5;
        for (size_t i = 0; x && kind == 1 && i < frames * 2; i++)
            x[i] = 0.3f * x[i] + 0.2f * check_rand_f(&seed);
        pn_audio_enc_opts opts = { .bits = 16 };
        pn_bytes fast = { 0 }, full = { 0 };
        const clock_t c0 = clock();
        CHECK(x && pn_audio_encode(x, frames, 2, 48000, PN_AUDIO_FLAC, &opts, &fast) == 0, "flac ranked search");
        const clock_t c1 = clock();
        pn_flac_set_search(1);
        CHECK(x && pn_audio_encode(x, frames, 2, 48000, PN_AUDIO_FLAC, &opts, &full) == 0, "flac exhaustive search");
        const clock_t c2 = clock();
        pn_flac_set_search(0);
        const char *what = kind ? "noisy" : "tonal";
        CHECK(full.len > 0 && fast.len <= full.len + full.len / 50,
              "%s: the ranked search wrote %zu bytes, the exhaustive %zu", what, fast.len, full.len);
        const double ms_fast = 1e3 * (double)(c1 - c0) / CLOCKS_PER_SEC;
        const double ms_full = 1e3 * (double)(c2 - c1) / CLOCKS_PER_SEC;
        printf("test_audio_encode: %s stereo, ranked search %zu bytes in %.0f ms, exhaustive %zu in %.0f ms "
               "(%+.2f %%)\n", what, fast.len, ms_fast, full.len, ms_full,
               full.len ? 100.0 * ((double)fast.len - (double)full.len) / (double)full.len : 0.0);
        pn_bytes_free(&fast);
        pn_bytes_free(&full);
        free(x);
    }
}

int main(void)
{
    pn_audio_enc_opts bad = { .bits = 12 };
    pn_bytes out = { 0 };
    float one = 0.0f;
    int err = 0;

    check_names();
    check_quantize();
    check_wav(1, 24000, 16);
    check_wav(2, 48000, 24);
    check_wav(2, 44100, 32);
    CHECK(pn_audio_encode(&one, 1, 1, 24000, PN_AUDIO_PCM, NULL, &out) == 0 && out.len == 2, "raw pcm");
    pn_bytes_free(&out);
    CHECK(pn_audio_encoder_begin(PN_AUDIO_FLAC, 1, 24000, &bad, &err) == NULL && err == PN_AUDIO_ERR_ARG,
          "flac refuses 12-bit");
    CHECK(pn_audio_encoder_begin(PN_AUDIO_WAV, 3, 24000, NULL, &err) == NULL, "3 channels refused");
    check_flac("mono24k16", 1, 24000, 16, 10000, 0);
    check_flac("stereo48k24", 2, 48000, 24, 20000, 0);
    check_flac("stereo441k16", 2, 44100, 16, 4096, 0);
    check_flac("silence", 1, 24000, 16, 8192, 1);
    check_flac("noise", 2, 48000, 16, 5000, 2);
    check_flac("tiny", 1, 24000, 16, 3, 0);
    check_stream_equals_whole(PN_AUDIO_WAV, 1, 24000, 16);
    check_stream_equals_whole(PN_AUDIO_FLAC, 2, 48000, 16);
    check_flac_threads();
    check_flac_search();
    return check_report("test_audio_encode");
}
