/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_mp3.c
 * @brief  MP3 encoder structure: every frame's header (sync, MPEG-1, Layer III, no CRC, asked
 *         bitrate / rate / mode), frame sizes from the header add up to the file (44.1 kHz
 *         padding pattern included), side info fits the frame (sum of part2_3_length <= main
 *         data bits), frame count covers input + lead-in, stream == whole buffer, bad
 *         arguments refused; decodes with `ffmpeg` (no errors) when installed.
 *
 * Audio quality (SNR through an independent decoder) is checked by the decoder-side tool kept
 * with the evaluation tooling; this test needs no decoder.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/audio_encode.h"

#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "audio_check.h"

static const int BITRATES[15] = { 0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320 };
static const int RATES[3] = { 44100, 48000, 32000 };

static uint32_t bits_at(const uint8_t *p, size_t bitpos, int n)
{
    uint32_t v = 0;
    for (int i = 0; i < n; i++, bitpos++)
        v = v << 1 | ((p[bitpos >> 3] >> (7 - (bitpos & 7))) & 1u);
    return v;
}

/* A rising chirp (100 Hz up to 40 % of the rate) under a slow envelope: aperiodic, so the
 * decoder lead-in aligns unambiguously. */
static float *make_tone(size_t n, int ch, int rate)
{
    float *x = malloc(sizeof(float) * n * (size_t)ch);
    double phase = 0.0;

    for (size_t i = 0; i < n; i++) {
        double t = (double)i / rate, f = 100.0 + 0.4 * rate * (double)i / (double)n;
        double v = (0.3 + 0.2 * sin(2 * M_PI * 1.7 * t)) * sin(phase);

        phase += 2 * M_PI * f / rate;
        for (int c = 0; c < ch; c++)
            x[i * (size_t)ch + (size_t)c] = (float)(c ? -0.7 * v : v);
    }
    return x;
}

/* Walk the frames; returns the frame count or -1. */
static long walk_frames(const pn_bytes *b, int ch, int rate, int kbps)
{
    size_t pos = 0;
    long frames = 0;

    while (pos + 4 <= b->len) {
        const uint8_t *h = b->data + pos;
        int br = (int)bits_at(h, 16, 4), sr = (int)bits_at(h, 20, 2), pad = (int)bits_at(h, 22, 1);
        int mode = (int)bits_at(h, 24, 2), side = ch == 1 ? 17 : 32, len, main_bits, used = 0;
        size_t sbit;

        if (bits_at(h, 0, 12) != 0xFFF || bits_at(h, 12, 1) != 1 || bits_at(h, 13, 2) != 1 ||
            bits_at(h, 15, 1) != 1) {
            fprintf(stderr, "  frame %ld: bad sync / version / layer / crc bit\n", frames);
            return -1;
        }
        if (sr > 2 || RATES[sr] != rate || BITRATES[br] != kbps || mode != (ch == 1 ? 3 : 0)) {
            fprintf(stderr, "  frame %ld: header %d kbps %d Hz mode %d\n", frames, BITRATES[br], RATES[sr], mode);
            return -1;
        }
        len = 144000 * kbps / rate + pad;
        if (pos + (size_t)len > b->len) {
            fprintf(stderr, "  frame %ld: runs past the end\n", frames);
            return -1;
        }
        /* side info: main_data_begin must be 0 (no reservoir), then 2 granules x ch x 59 bits */
        if (bits_at(h, 32, 9) != 0)
            return -1;
        sbit = 32 + 9 + (ch == 1 ? 5 : 3) + 4 * (size_t)ch;
        for (int g = 0; g < 2 * ch; g++, sbit += 59) {
            used += (int)bits_at(h, sbit, 12);
            if (bits_at(h, sbit + 12, 9) > 288 || bits_at(h, sbit + 33, 1) != 0)
                return -1;
        }
        main_bits = len * 8 - 32 - side * 8;
        if (used > main_bits) {
            fprintf(stderr, "  frame %ld: %d main-data bits in a %d-bit frame body\n", frames, used, main_bits);
            return -1;
        }
        pos += (size_t)len;
        frames++;
    }
    return pos == b->len ? frames : -1;
}

/* Lag (in input samples) of the decoded channel 0 against the input, by cross-correlation. */
static size_t best_lag(const float *x, size_t nx, const float *y, size_t ny, int ch, size_t step)
{
    size_t best = 0;
    double best_c = -1e300;

    for (size_t lag = 0; lag < 2500; lag++) {
        double c = 0.0;
        for (size_t i = 0; i < nx && i < 16384 && (i + lag) * step < ny; i++)
            c += (double)x[i * (size_t)ch] * y[(i + lag) * step * (size_t)ch];
        if (c > best_c) {
            best_c = c;
            best = lag;
        }
    }
    return best;
}

/* Decode with ffmpeg (when installed) and require SNR >= 30 dB against the input after aligning
 * the lead-in: an independent decoder must hear the signal, not just parse the frames (ffmpeg
 * conceals damaged frames without an error, so "decodes" alone proves little). */
static void external_decode(const pn_bytes *b, const char *name, const float *x, size_t n, int ch,
                            size_t step)
{
    char path[256], raw[256], cmd[768];
    FILE *fp;
    float *y;
    size_t ny, lag;
    long size;
    double sig = 0.0, err = 0.0, snr;

    if (system("command -v ffmpeg >/dev/null 2>&1") != 0)
        return;
    mkdir("build", 0755);
    mkdir("build/tests-out", 0755);
    snprintf(path, sizeof(path), "build/tests-out/%s.mp3", name);
    snprintf(raw, sizeof(raw), "build/tests-out/%s.f32", name);
    fp = fopen(path, "wb");
    if (!fp)
        return;
    fwrite(b->data, 1, b->len, fp);
    fclose(fp);
    snprintf(cmd, sizeof(cmd), "ffmpeg -nostdin -v error -y -f mp3 -i '%s' -f f32le '%s'", path, raw);
    CHECK(system(cmd) == 0, "ffmpeg decodes %s", path);
    fp = fopen(raw, "rb");
    if (!fp)
        return;
    fseek(fp, 0, SEEK_END);
    size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    y = malloc((size_t)size + 4);
    ny = fread(y, 1, (size_t)size, fp) / sizeof(float) / (size_t)ch;
    fclose(fp);
    lag = best_lag(x, n, y, ny, ch, step);
    for (size_t i = 0; i < n && (i + lag) * step < ny; i++)
        for (int c = 0; c < ch; c++) {
            double a = x[i * (size_t)ch + (size_t)c];
            double d = a - y[(i + lag) * step * (size_t)ch + (size_t)c];
            sig += a * a;
            err += d * d;
        }
    snr = 10.0 * log10(sig / (err > 0.0 ? err : 1e-30));
    CHECK(snr >= 30.0, "%s: ffmpeg-decoded SNR %.1f dB (want >= 30)", name, snr);
    free(y);
}

static void check_case(const char *name, int ch, int in_rate, int kbps, size_t n)
{
    float *x = make_tone(n, ch, in_rate);
    pn_audio_enc_opts opts = { .bitrate_kbps = kbps };
    pn_bytes whole = { 0 }, stream = { 0 };
    int rate = in_rate < 32000 ? 2 * in_rate : in_rate;
    size_t coded = (in_rate < 32000 ? 2 * n : n), pos;
    long frames, want_min = (long)((coded + 480 + 576 + 1151) / 1152);
    pn_audio_encoder *enc;

    CHECK(pn_audio_encode(x, n, ch, in_rate, PN_AUDIO_MP3, &opts, &whole) == 0, "%s encodes", name);
    frames = walk_frames(&whole, ch, rate, kbps);
    CHECK(frames >= want_min && frames <= want_min + 1, "%s: %ld frames (want %ld)", name, frames, want_min);
    CHECK(fabs((double)whole.len - frames * 144000.0 * kbps / rate) <= 1.0,
          "%s: %zu bytes = the nominal bitrate (padding)", name, whole.len);
    enc = pn_audio_encoder_begin(PN_AUDIO_MP3, ch, in_rate, &opts, NULL);
    for (pos = 0; pos < n; pos += 1000)
        pn_audio_encoder_push(enc, x + pos * (size_t)ch, pos + 1000 > n ? n - pos : 1000, &stream);
    CHECK(pn_audio_encoder_end(enc, &stream) == 0, "%s stream end", name);
    CHECK(stream.len == whole.len && memcmp(stream.data, whole.data, whole.len) == 0,
          "%s: streaming equals whole buffer", name);
    if (n >= 4000) /* a few ms at the lowest bitrate is a structure case only */
        external_decode(&whole, name, x, n, ch, in_rate < 32000 ? 2 : 1);
    pn_bytes_free(&stream);
    pn_bytes_free(&whole);
    free(x);
}

int main(void)
{
    int err = 0;

    check_case("mono24k128", 1, 24000, 128, 24000);
    check_case("stereo48k192", 2, 48000, 192, 30000);
    check_case("stereo441k128", 2, 44100, 128, 44100);
    check_case("mono32k64", 1, 32000, 64, 5000);
    check_case("mono16k64", 1, 16000, 64, 16000);
    check_case("mono16k32tiny", 1, 16000, 32, 100);
    CHECK(pn_audio_encoder_begin(PN_AUDIO_MP3, 1, 8000, NULL, &err) == NULL && err == PN_AUDIO_ERR_ARG,
          "8 kHz refused");
    {
        pn_audio_enc_opts bad = { .bitrate_kbps = 100 };
        CHECK(pn_audio_encoder_begin(PN_AUDIO_MP3, 1, 48000, &bad, &err) == NULL, "100 kbit/s refused");
    }
    return check_report("test_audio_mp3");
}
