/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_ref_check.c
 * @brief  Kokoro CPU forward vs the ONNX reference dump (run by hand: needs the model):
 *           kokoro_ref_check <kokoro.gguf> <voice> <ids.txt> <refdump_dir> [seed]
 *         For every "<id>\t<ids>" line: our waveform length vs the reference (= 600 x sum of
 *         durations, so equal lengths mean equal total duration), per-chunk SNR of ours
 *         against the reference, and our durations printed.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/kokoro.h"

/* Our durations vs the reference's <id>.dur.i32 (when the dump has it). 1 if identical; a
 * mismatch is printed with our unrounded value and counted as a tie when it sits within 0.05
 * of .5 (a rounding tie the two float paths can split differently). */
static int compare_durations(const char *dir, const char *id, const pn_kokoro_out *out, int *ties)
{
    char path[1024];
    int32_t ref[PN_KOKORO_MAX_IDS];
    FILE *f;
    size_t n;
    int same = 1;

    snprintf(path, sizeof(path), "%s/%s.dur.i32", dir, id);
    if (!(f = fopen(path, "rb")))
        return -1;
    n = fread(ref, sizeof(int32_t), PN_KOKORO_MAX_IDS, f);
    fclose(f);
    if (n != (size_t)out->n_durations) {
        printf("  %s: %zu reference durations, ours %d\n", id, n, out->n_durations);
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        float frac;
        int tie;

        if (ref[i] == out->durations[i])
            continue;
        frac = out->durations_raw[i] - floorf(out->durations_raw[i]);
        tie = fabsf(frac - 0.5f) < 0.05f;
        printf("  %s: id %zu ours %d (%.4f) ref %d%s\n", id, i, out->durations[i], out->durations_raw[i], ref[i],
               tie ? " [tie]" : "");
        *ties += tie;
        same = 0;
    }
    return same;
}

int main(int argc, char **argv)
{
    char err[256], line[65536], path[1024];
    pn_kokoro *m;
    float *pack = malloc(sizeof(float) * PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE);
    FILE *in;
    int chunks = 0, same_len = 0, same_dur = 0, with_dur = 0, ties = 0, cmp;

    if (argc < 5) {
        fprintf(stderr, "usage: %s <kokoro.gguf> <voice> <ids.txt> <refdump_dir> [seed]\n", argv[0]);
        return 2;
    }
    m = pn_kokoro_load(argv[1], pn_voc_ops_cpu(), err, sizeof(err));
    if (!m || pn_kokoro_voice_pack(m, argv[2], pack, err, sizeof(err)) != 0) {
        fprintf(stderr, "load: %s\n", err);
        return 1;
    }
    in = fopen(argv[3], "r");
    while (in && fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t'), *p;
        int ids[512], n = 0;
        pn_kokoro_out out;
        FILE *rf;
        float *ref;
        long ref_n;
        double sig = 0, e = 0;

        if (!tab)
            continue;
        *tab = 0;
        for (p = tab + 1; n < 510;) {
            char *end;
            long v = strtol(p, &end, 10);
            if (end == p)
                break;
            ids[n++] = (int)v;
            p = end;
        }
        if (pn_kokoro_synth(m, ids, n, pack + (size_t)(n - 1) * PN_KOKORO_STYLE, 1.0f,
                            argc > 5 ? strtoull(argv[5], NULL, 10) : 1, &out, err, sizeof(err)) != 0) {
            fprintf(stderr, "%s: %s\n", line, err);
            continue;
        }
        snprintf(path, sizeof(path), "%s/%s.f32", argv[4], line);
        rf = fopen(path, "rb");
        fseek(rf, 0, SEEK_END);
        ref_n = ftell(rf) / 4;
        fseek(rf, 0, SEEK_SET);
        ref = malloc(sizeof(float) * (size_t)ref_n);
        if (fread(ref, 4, (size_t)ref_n, rf) != (size_t)ref_n)
            ref_n = 0;
        fclose(rf);
        for (long i = 0; i < ref_n && i < (long)out.samples; i++) {
            sig += (double)ref[i] * ref[i];
            e += ((double)ref[i] - out.pcm[i]) * ((double)ref[i] - out.pcm[i]);
        }
        printf("%s: ours %zu samples, ref %ld, SNR vs ref %.2f dB, durations", line, out.samples, ref_n,
               10 * log10(sig / (e > 0 ? e : 1e-30)));
        for (int i = 0; i < out.n_durations; i++)
            printf(" %d", out.durations[i]);
        printf("\n");
        chunks++;
        same_len += (long)out.samples == ref_n;
        if ((long)out.samples != ref_n) { /* the ids whose rounding sat near .5: where a frame can flip */
            printf("  %s: %+ld frames vs the reference; near-.5 durations:", line,
                   ((long)out.samples - ref_n) / PN_KOKORO_SAMPLES_PER_FRAME);
            for (int i = 0; i < out.n_durations; i++) {
                float frac = out.durations_raw[i] - floorf(out.durations_raw[i]);
                if (fabsf(frac - 0.5f) < 0.05f)
                    printf(" id %d %.4f", i, out.durations_raw[i]);
            }
            printf("\n");
        }
        cmp = compare_durations(argv[4], line, &out, &ties);
        same_dur += cmp == 1;
        with_dur += cmp >= 0;
        snprintf(path, sizeof(path), "%s/%s.ours.f32", argv[4], line);
        rf = fopen(path, "wb");
        fwrite(out.pcm, 4, out.samples, rf);
        fclose(rf);
        free(ref);
        pn_kokoro_out_free(&out);
    }
    printf("%d chunks, %d with the reference's length (= equal total duration)\n", chunks, same_len);
    if (with_dur)
        printf("%d with reference durations: %d identical (%.1f %%), %d tie mismatches\n", with_dur, same_dur,
               100.0 * same_dur / with_dur, ties);
    else
        printf("the reference has no per-id durations: total length only\n");
    pn_kokoro_free(m);
    free(pack);
    return 0;
}
