/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_stage_run.c
 * @brief  Run one acestep.cpp request JSON (caption, lyrics, metas, seed, steps, shift, audio_codes) through the
 *         ACE-Step C oracle's DiT side and write every stage in the reference's dump format (one `<stage>.bin` of
 *         [ndims:i32][shape:i32 x ndims][f32 x numel] per stage), with the reference's shape conventions: graph
 *         stages [cols, rows] (a single row: [cols]), host stages [rows, cols]. For the G1a comparison (ace_cmp).
 *
 * Usage: acestep_stage_run <dit.gguf> <text-encoder.gguf> <request.json> <out_dir> [--dcw off|double] [--threads N]
 *        [--vae <oobleck-vae.gguf> [--wav song.wav]]   (--vae: decode, dump vae_audio; --wav: the post-processed song)
 *        [--force <ref_dir>]   (teacher forcing: the DiT reads the reference's enc_hidden, and each step starts
 *                               from its noise / dit_stepN_xt)
 *        [--die N]   (the DiT side, the text encoder (BF16 as stored) and the VAE on CUDA die N; the decode's wall
 *                     time printed, and with PN_VOC_CUDA_PROFILE=1 the VAE's time per op)
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "../src/audio/audio_encode.h"
#include "../src/models/acestep.h"
#include "../src/models/vocoder_ops_cuda.h"
#include "../src/serve/json_reader.h"

static const char *out_dir, *force_dir;
static int force_bad;

/* --force: after a stage the DiT reads is dumped (`enc_hidden`, `noise`, then each `dit_stepN_xt`), overwrite it
 * with the reference's dump of that stage, so every step's velocity sees the reference's input and dit_stepN_vt
 * measures one step's error alone. The dump is handed the pipeline's own malloc'd buffer, so writing through the
 * cast is defined. Each forced stage logs a `forced <stage>` line. */
static void force_x(const char *name, const float *d, size_t n)
{
    const size_t len = strlen(name);
    if (!force_dir || (strcmp(name, "enc_hidden") != 0 && strcmp(name, "noise") != 0 &&
                       (strncmp(name, "dit_step", 8) != 0 || len < 3 || strcmp(name + len - 3, "_xt") != 0)))
        return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", force_dir, name);
    FILE *f = fopen(path, "rb");
    int32_t nd = 0, shape[8];
    size_t numel = 1;
    int ok = f && fread(&nd, 4, 1, f) == 1 && nd > 0 && nd <= 8 && fread(shape, 4, (size_t)nd, f) == (size_t)nd;
    for (int i = 0; ok && i < nd; i++)
        numel *= (size_t)shape[i];
    ok = ok && numel == n && fread((float *)d, sizeof(float), n, f) == n;
    if (f)
        fclose(f);
    if (!ok) {
        fprintf(stderr, "acestep_stage_run: cannot force %s from %s\n", name, path);
        force_bad = 1;
    } else {
        fprintf(stderr, "acestep_stage_run: forced %s\n", name);
    }
}

/* The stages the reference reads out of its graph (ggml order: [ne0 = cols, ne1 = rows]). */
static int graph_stage(const char *name)
{
    static const char *const g[] = { "tproj", "temb", "temb_t", "temb_r", "hidden_after_proj_in", "proj_in_input",
                                     "enc_after_cond_emb", "layer0_sa_input", "layer0_q_after_rope",
                                     "layer0_k_after_rope", "layer0_sa_output", "layer0_attn_out",
                                     "layer0_after_self_attn", "layer0_after_cross_attn" };
    for (size_t i = 0; i < sizeof(g) / sizeof(g[0]); i++)
        if (strcmp(name, g[i]) == 0)
            return 1;
    return strncmp(name, "hidden_after_layer", 18) == 0;
}

static void write_stage(const char *name, const float *d, int rows, int cols, void *user)
{
    (void)user;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", out_dir, name);
    int32_t shape[2], nd = 2;
    if (graph_stage(name)) {
        if (rows == 1 || strcmp(name, "tproj") == 0)
            nd = 1, shape[0] = rows * cols;
        else
            shape[0] = cols, shape[1] = rows;
    } else {
        shape[0] = rows, shape[1] = cols;
    }
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(&nd, 4, 1, f) != 1 || fwrite(shape, 4, (size_t)nd, f) != (size_t)nd ||
        fwrite(d, sizeof(float), (size_t)rows * cols, f) != (size_t)rows * cols)
        fprintf(stderr, "acestep_stage_run: cannot write %s\n", path);
    if (f)
        fclose(f);
    force_x(name, d, (size_t)rows * cols);
}

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *b = NULL;
    long n = -1;
    if (f && fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 && (b = malloc((size_t)n + 1)))
        b[fread(b, 1, (size_t)n, f)] = 0;
    if (f)
        fclose(f);
    return b;
}

/* "1,2,3" -> ids (malloc'd), count in *n; NULL for no codes. */
static int *parse_codes(const char *s, int *n)
{
    *n = 0;
    if (!s || !*s)
        return NULL;
    int cap = 1;
    for (const char *p = s; *p; p++)
        cap += *p == ',';
    int *c = malloc(sizeof(int) * (size_t)cap);
    for (char *p = (char *)s, *e; c && *p; p = *e ? e + 1 : e) {
        c[(*n)++] = (int)strtol(p, &e, 10);
        if (e == p)
            break;
    }
    return c;
}

static const char *str(const jr_value *o, const char *k)
{
    return jr_as_string(jr_object_get(o, k));
}

/* Decode x0 (dumping vae_audio) and, with `wav`, write the post-processed song as 16-bit WAV. 0 or 1. */
static int song(pn_acestep *a, const float *x0, int T, const char *wav)
{
    const size_t n = pn_acestep_samples(a, T);
    const int ch = a->vae.audio_ch;
    float *audio = malloc(sizeof(float) * n * (size_t)ch), *pcm = wav ? malloc(sizeof(float) * n * (size_t)ch) : NULL;
    pn_bytes b = { 0 };
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = !audio || (wav && !pcm) || pn_acestep_decode(a, x0, T, 0, 0, audio, NULL, NULL, write_stage, NULL) != 0;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("acestep_stage_run: VAE decode of %d frames in %.2f s\n", T,
           (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec));
    if (getenv("PN_VOC_CUDA_PROFILE"))
        pn_voc_cuda_profile_report(stdout);
    if (!rc && wav) {
        const double g = pn_acestep_post(audio, ch, n, pcm);
        FILE *f = pn_audio_encode(pcm, n, ch, PN_ACE_SAMPLE_RATE, PN_AUDIO_WAV, NULL, &b) == 0 ? fopen(wav, "wb") : NULL;
        rc = !f || fwrite(b.data, 1, b.len, f) != b.len;
        if (f)
            rc |= fclose(f) != 0;
        printf("acestep_stage_run: %zu samples x %d, gain %.4f -> %s\n", n, ch, g, wav);
    }
    pn_bytes_free(&b);
    free(audio);
    free(pcm);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dit.gguf> <text-encoder.gguf> <request.json> <out_dir> [--dcw off|double] "
                        "[--threads N] [--vae <oobleck-vae.gguf> [--wav song.wav]] [--force <ref_dir>] [--die N]\n", argv[0]);
        return 2;
    }
    out_dir = argv[4];
    mkdir(out_dir, 0755);
    int threads = 0, dcw_off = 1, die = -1;
    const char *vae = NULL, *wav = NULL;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--threads") == 0)
            threads = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--dcw") == 0)
            dcw_off = strcmp(argv[i + 1], "double") != 0;
        else if (strcmp(argv[i], "--vae") == 0)
            vae = argv[i + 1];
        else if (strcmp(argv[i], "--wav") == 0)
            wav = argv[i + 1];
        else if (strcmp(argv[i], "--force") == 0)
            force_dir = argv[i + 1];
        else if (strcmp(argv[i], "--die") == 0)
            die = atoi(argv[i + 1]);
    }
    char *json = slurp(argv[3]);
    jr_value *j = json ? jr_parse(json) : NULL;
    if (!j) {
        fprintf(stderr, "acestep_stage_run: cannot read %s\n", argv[3]);
        return 1;
    }
    pn_acestep_req r;
    memset(&r, 0, sizeof(r));
    r.prompt.caption = str(j, "caption");
    r.prompt.lyrics = str(j, "lyrics");
    r.prompt.language = str(j, "vocal_language");
    r.prompt.key = str(j, "keyscale");
    r.prompt.time_sig = str(j, "timesignature");
    r.prompt.bpm = (int)jr_as_number(jr_object_get(j, "bpm"), 0);
    r.prompt.duration_s = jr_as_number(jr_object_get(j, "duration"), 0);
    int *codes = parse_codes(str(j, "audio_codes"), &r.n_codes);
    r.codes = codes;
    pn_ace_sample_defaults(&r.sample);
    r.sample.steps = (int)jr_as_number(jr_object_get(j, "inference_steps"), 8);
    r.sample.shift = (float)jr_as_number(jr_object_get(j, "shift"), 3.0);
    r.sample.seed = (uint64_t)(int64_t)jr_as_number(jr_object_get(j, "seed"), 0);
    if (dcw_off)
        r.sample.dcw.mode = PN_ACE_DCW_OFF;

    pn_acestep a;
    pn_ace_backend be;
    char why[256] = "";
    int rc = 1;
    if (die >= 0 && pn_ace_backend_cuda(die, &be, why, sizeof(why)) != 0) {
        fprintf(stderr, "acestep_stage_run: die %d: %s\n", die, why);
        return 1;
    }
    const pn_llama_view_format te_fmt = die >= 0 ? PN_LLAMA_VIEW_BF16 : PN_LLAMA_VIEW_F32;
    if (pn_acestep_open_on(&a, argv[1], argv[2], threads, te_fmt, die >= 0 ? &be : NULL) == 0 &&
        (!vae || pn_acestep_open_vae(&a, vae, threads) == 0)) {
        const int T = pn_acestep_frames(&a, &r);
        float *x0 = T > 0 ? malloc(sizeof(float) * (size_t)T * a.dit.out_ch) : NULL;
        rc = x0 && pn_acestep_latents(&a, &r, x0, NULL, NULL, write_stage, NULL) == PN_DIFF_OK && !force_bad ? 0 : 1;
        if (!rc && vae)
            rc = song(&a, x0, T, wav);
        printf("acestep_stage_run: T %d codes %d %s\n", T, r.n_codes, rc ? "FAILED" : "ok");
        free(x0);
        pn_acestep_close(&a);
    }
    free(codes);
    jr_free(j);
    free(json);
    return rc;
}
