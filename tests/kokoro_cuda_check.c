/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_cuda_check.c
 * @brief  Kokoro on one CUDA die against the CPU oracle (run by hand or as a job:
 *         needs the model and a die):
 *           kokoro_cuda_check <kokoro.gguf|.ingot> <voice> <ids.txt> [seed] [out_dir]
 *         Loads the model on the die first (load time, host RSS peak, device bytes), then on the
 *         CPU. For every "<id>\t<ids>" line, both synthesise with the same seed (the same injected
 *         noise): durations must be identical and the waveform SNR vs the CPU at least 35 dB per
 *         line (the harmonic source integrates F0, so builds that are not bit-identical differ
 *         by more than float rounding; max |d| is reported). Prints die
 *         time per audio second and kernel launches per audio second; @assay metric lines.
 *         out_dir: the die's waveforms as <id>.cuda.f32. KOKORO_MIN_SNR_DB sets the bound. Exit 0
 *         only when every line passes.
 *         --cpu-dump DIR: the CPU oracle alone (no die; for a CPU box), <id>.cpu.f32 + <id>.dur.i32.
 *         --cpu-ref DIR: compare the die against such a dump instead of running the CPU here.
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
#include <sys/resource.h>
#include <time.h>

#include "../src/models/kokoro.h"
#include "../src/models/vocoder_ops_cuda.h"

#define DIE_MIN_SNR_DB 35.0   /* per line; KOKORO_MIN_SNR_DB overrides (the gate's red run) */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double rss_peak_mb(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / 1048576.0;   /* bytes */
#else
    return (double)ru.ru_maxrss / 1024.0;      /* KiB */
#endif
}

/* Non-finite by its bits (-ffast-math builds: x != x proves nothing). */
static int nonfinite(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return (u & 0x7f800000u) == 0x7f800000u;
}

static int parse_ids(char *s, int *ids)
{
    int n = 0;
    while (n < 510) {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s)
            break;
        ids[n++] = (int)v;
        s = end;
    }
    return n;
}

/* <dir>/<id>.<ext>: write n elements of size sz, or read them into a malloc'd buffer (count in *n). */
static int write_file(const char *dir, const char *id, const char *ext, const void *p, size_t sz, size_t n)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.%s", dir, id, ext);
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    size_t w = fwrite(p, sz, n, f);
    return fclose(f) == 0 && w == n ? 0 : -1;
}

static void *read_file(const char *dir, const char *id, const char *ext, size_t sz, size_t *n)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.%s", dir, id, ext);
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = len > 0 ? malloc((size_t)len) : NULL;
    *n = p ? (size_t)len / sz : 0;
    if (p && fread(p, sz, *n, f) != *n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

/* --cpu-dump: the CPU oracle alone (no die), <id>.cpu.f32 + <id>.dur.i32 per line. */
static int cpu_dump(const char *model, const char *voice, const char *ids_path, uint64_t seed,
                    const char *dir)
{
    char err[512], line[8192];
    static float pack[PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE];
    pn_kokoro *c = pn_kokoro_load(model, pn_voc_ops_cpu(), err, sizeof(err));
    FILE *in = fopen(ids_path, "r");
    if (!c || !in || pn_kokoro_voice_pack(c, voice, pack, err, sizeof(err)) != 0) {
        fprintf(stderr, "kokoro_cuda_check --cpu-dump: %s\n", c && in ? err : "cannot open the model or ids");
        return 1;
    }
    int lines = 0, bad = 0;
    while (fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t');
        int ids[512], n;
        pn_kokoro_out o;
        if (!tab)
            continue;
        *tab = 0;
        if ((n = parse_ids(tab + 1, ids)) == 0)
            continue;
        double t = now_s();
        if (pn_kokoro_synth(c, ids, n, pack + (size_t)(n - 1) * PN_KOKORO_STYLE, 1.0f, seed, &o, err,
                            sizeof(err)) != 0 ||
            write_file(dir, line, "cpu.f32", o.pcm, sizeof(float), o.samples) != 0 ||
            write_file(dir, line, "dur.i32", o.durations, sizeof(int), (size_t)o.n_durations) != 0) {
            fprintf(stderr, "%s: %s\n", line, err);
            bad++;
        } else {
            printf("  %s: %d ids, %.2f s audio, CPU %.1f ms\n", line, n, (double)o.samples / PN_KOKORO_RATE,
                   (now_s() - t) * 1e3);
            lines++;
        }
        pn_kokoro_out_free(&o);
    }
    fclose(in);
    pn_kokoro_free(c);
    printf("kokoro_cuda_check --cpu-dump: %d lines written to %s, %d failed\n", lines, dir, bad);
    return bad == 0 && lines > 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);   /* one line per sentence as it finishes */
    char err[512], line[8192];
    static float pack[PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE];
    const char *cpu_ref = NULL, *dump = NULL, *pos[8];
    int np = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu-ref") && i + 1 < argc)
            cpu_ref = argv[++i];
        else if (!strcmp(argv[i], "--cpu-dump") && i + 1 < argc)
            dump = argv[++i];
        else if (np < 8)
            pos[np++] = argv[i];
    }
    if (np < 3) {
        fprintf(stderr, "usage: %s <kokoro.gguf|.ingot> <voice> <ids.txt> [seed] [out_dir] "
                "[--cpu-ref DIR | --cpu-dump DIR]\n", argv[0]);
        return 2;
    }
    uint64_t seed = np > 3 ? strtoull(pos[3], NULL, 10) : 1;
    const char *out_dir = np > 4 ? pos[4] : NULL;
    if (dump)
        return cpu_dump(pos[0], pos[1], pos[2], seed, dump);
    const pn_voc_ops *cuda = pn_voc_ops_cuda(0, err, sizeof(err));
    if (!cuda) {
        fprintf(stderr, "kokoro_cuda_check: %s\n", err);
        return 1;
    }
    double rss0 = rss_peak_mb(), t0 = now_s();
    pn_kokoro *g = pn_kokoro_load(pos[0], cuda, err, sizeof(err));
    pn_voc_cuda_sync();
    double load_s = now_s() - t0, rss_load = rss_peak_mb();
    size_t dev_peak, dev_now = pn_voc_cuda_bytes(&dev_peak);
    if (!g || pn_voc_cuda_take_error(err, sizeof(err))) {
        fprintf(stderr, "kokoro_cuda_check: die load: %s\n", err);
        return 1;
    }
    printf("load on the die: %.2f s, host RSS peak %.0f MB (%.0f before), device %.1f MB\n", load_s,
           rss_load, rss0, (double)dev_now / 1048576.0);
    printf("@assay metric step=0 load_s=%.3f\n@assay metric step=0 load_rss_peak_mb=%.1f\n"
           "@assay metric step=0 weights_dev_mb=%.1f\n", load_s, rss_load, (double)dev_now / 1048576.0);
    pn_kokoro *c = cpu_ref ? NULL : pn_kokoro_load(pos[0], pn_voc_ops_cpu(), err, sizeof(err));
    if ((!c && !cpu_ref) || pn_kokoro_voice_pack(c ? c : g, pos[1], pack, err, sizeof(err)) != 0) {
        fprintf(stderr, "kokoro_cuda_check: CPU load / voice: %s\n", err);
        return 1;
    }
    FILE *in = fopen(pos[2], "r");
    if (!in) {
        fprintf(stderr, "kokoro_cuda_check: cannot open %s\n", pos[2]);
        return 1;
    }
    int lines = 0, bad = 0;
    double worst = 0.0, audio_total = 0.0, die_total = 0.0, cpu_total = 0.0;
    double worst_snr = 1e30, min_snr = getenv("KOKORO_MIN_SNR_DB") ? atof(getenv("KOKORO_MIN_SNR_DB")) : DIE_MIN_SNR_DB;
    unsigned long long launches_total = 0;
    while (fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t');
        int ids[512], n;
        pn_kokoro_out oc, og;
        if (!tab)
            continue;
        *tab = 0;
        if ((n = parse_ids(tab + 1, ids)) == 0)
            continue;
        const float *style = pack + (size_t)(n - 1) * PN_KOKORO_STYLE;
        double tc = now_s();
        memset(&oc, 0, sizeof(oc));
        if (cpu_ref) {   /* the oracle's dump from a CPU box */
            size_t nd = 0;
            oc.pcm = read_file(cpu_ref, line, "cpu.f32", sizeof(float), &oc.samples);
            oc.durations = read_file(cpu_ref, line, "dur.i32", sizeof(int), &nd);
            oc.n_durations = (int)nd;
            if (!oc.pcm || !oc.durations) {
                fprintf(stderr, "%s: no CPU reference in %s\n", line, cpu_ref);
                pn_kokoro_out_free(&oc);
                bad++;
                continue;
            }
        } else if (pn_kokoro_synth(c, ids, n, style, 1.0f, seed, &oc, err, sizeof(err)) != 0) {
            fprintf(stderr, "%s: CPU: %s\n", line, err);
            bad++;
            continue;
        }
        tc = cpu_ref ? 0.0 : now_s() - tc;
        unsigned long long l0 = pn_voc_cuda_launches();
        double tg = now_s();
        int rc = pn_kokoro_synth(g, ids, n, style, 1.0f, seed, &og, err, sizeof(err));
        pn_voc_cuda_sync();
        tg = now_s() - tg;
        unsigned long long launches = pn_voc_cuda_launches() - l0;
        char derr[256];
        if (rc != 0 || pn_voc_cuda_take_error(derr, sizeof(derr))) {
            fprintf(stderr, "%s: die: %s\n", line, rc != 0 ? err : derr);
            pn_kokoro_out_free(&oc);
            if (rc == 0)
                pn_kokoro_out_free(&og);
            bad++;
            continue;
        }
        lines++;
        int same_dur = oc.n_durations == og.n_durations && oc.samples == og.samples &&
                       memcmp(oc.durations, og.durations, sizeof(int) * (size_t)oc.n_durations) == 0;
        double d = 0.0, sig = 0.0, err2 = 0.0, snr = -1e30;
        if (same_dur) {
            for (size_t i = 0; i < oc.samples; i++) {
                if (nonfinite(oc.pcm[i]) || nonfinite(og.pcm[i])) {
                    d = 1e30;
                    err2 = 1e30;
                    break;
                }
                double e = (double)og.pcm[i] - (double)oc.pcm[i];
                if (fabs(e) > d)
                    d = fabs(e);
                err2 += e * e;
                sig += (double)oc.pcm[i] * oc.pcm[i];
            }
            snr = 10.0 * log10((sig + 1e-30) / (err2 + 1e-30));
        }
        double audio_s = (double)oc.samples / PN_KOKORO_RATE;
        printf("  %s: %d ids, %.2f s audio, durations %s, SNR %.1f dB, max |d| %.3g, die %.1f ms (%.1f ms/audio s), "
               "CPU %.1f ms, %llu launches (%.0f / audio s)\n", line, n, audio_s,
               same_dur ? "identical" : "DIFFER", snr, same_dur ? d : -1.0, tg * 1e3, tg * 1e3 / audio_s,
               tc * 1e3, launches, (double)launches / audio_s);
        if (!same_dur)
            for (int i = 0; i < oc.n_durations && i < og.n_durations; i++)
                if (oc.durations[i] != og.durations[i])
                    printf("    id %d: CPU %d (%.4f) die %d (%.4f)\n", i, oc.durations[i],
                           oc.durations_raw ? oc.durations_raw[i] : (float)oc.durations[i], og.durations[i], og.durations_raw[i]);
        if (!same_dur || !(snr >= min_snr))
            bad++;
        if (same_dur && d > worst)
            worst = d;
        if (snr < worst_snr)
            worst_snr = snr;
        audio_total += audio_s;
        die_total += tg;
        cpu_total += tc;
        launches_total += launches;
        if (out_dir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s.cuda.f32", out_dir, line);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(og.pcm, sizeof(float), og.samples, f);
                fclose(f);
            }
        }
        pn_kokoro_out_free(&oc);
        pn_kokoro_out_free(&og);
    }
    fclose(in);
    if (getenv("PN_VOC_CUDA_PROFILE") && atoi(getenv("PN_VOC_CUDA_PROFILE"))) {
        printf("die time per op (every launch synced, %.2f s audio):\n", audio_total);
        pn_voc_cuda_profile_report(stdout);
    }
    pn_voc_cuda_bytes(&dev_peak);
    if (audio_total > 0) {
        printf("@assay metric step=0 die_vs_cpu_min_snr_db=%.2f\n", worst_snr);
        printf("@assay metric step=0 die_vs_cpu_max_abs=%.6g\n@assay metric step=0 die_ms_per_audio_s=%.3f\n"
               "@assay metric step=0 cpu_ms_per_audio_s=%.3f\n@assay metric step=0 rtf_die=%.5f\n"
               "@assay metric step=0 launches_per_audio_s=%.1f\n@assay metric step=0 dev_peak_mb=%.1f\n"
               "@assay metric step=0 die_vs_cpu_fail_lines=%d\n",
               worst, die_total * 1e3 / audio_total, cpu_total * 1e3 / audio_total,
               die_total / audio_total, (double)launches_total / audio_total,
               (double)dev_peak / 1048576.0, bad);
    }
    printf("kokoro_cuda_check: %d lines, %d failing, worst SNR %.1f dB (bound %.1f), worst max |d| %.3g, "
           "%.2f s audio\n", lines, bad, worst_snr, min_snr, worst, audio_total);
    pn_kokoro_free(c);
    pn_kokoro_free(g);
    return bad == 0 && lines > 0 ? 0 : 1;
}
