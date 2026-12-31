/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_cli.c
 * @brief  `moltra music`: one ACE-Step 1.5 song from a model directory on the CPU, written as WAV / FLAC / MP3 (from
 *         the output's extension, or --format), with the plan and per-stage timing on stderr.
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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../audio/audio_encode.h"
#include "../serve/json_reader.h"
#include "acestep_song.h"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: moltra music --model <dir> --prompt <caption> [--lyrics <text> | --lyrics-file <path>]\n"
            "                    [--duration <s>] [--bpm <n>] [--key \"<note> major|minor\"] [--time-sig <2|3|4|6>]\n"
            "                    [--language <code>] [--seed <n>] [--steps <n>] [--shift <x>] [--no-plan]\n"
            "                    [--dcw off|low|high|double|pix] [--threads <n>] [--f32] [--format wav|flac|mp3]\n"
            "                    -o <song.flac>\n"
            "       moltra music --model <dir> --request <acestep.cpp request.json> [options above] -o <song.flac>\n"
            "  The model directory holds the four parts (" PN_ACE_DIT_FILE ", " PN_ACE_TE_FILE ",\n"
            "  " PN_ACE_VAE_FILE ", " PN_ACE_LM_FILE "; each may be its .ingot). No lyrics = instrumental.\n"
            "  --no-plan skips the LM (DiT-only, 30 s unless --duration). --dcw: the sampler's correction (double).\n"
            "  A request file sets caption, lyrics, duration, bpm, keyscale, timesignature, vocal_language, seed,\n"
            "  thinking, inference_steps, shift, dcw_mode, dcw_scaler, dcw_high_scaler and audio_codes (the LM's\n"
            "  codes: the song uses them and no LM runs); options after it override. --f32 keeps the LM and text\n"
            "  encoder matrices in f32 (the reference check; BF16 is the default: the same products, half the\n"
            "  memory).\n");
}

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *b = NULL;
    long n = -1;
    if (f && fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (b = malloc((size_t)n + 1)))
        b[fread(b, 1, (size_t)n, f)] = 0;
    if (f)
        fclose(f);
    return b;
}

int pn_acestep_dcw_mode_parse(const char *name, pn_ace_dcw_mode *mode)
{
    static const char *const names[] = { "off", "low", "high", "double", "pix" };
    for (int i = 0; name && i < (int)(sizeof(names) / sizeof(names[0])); i++)
        if (strcmp(name, names[i]) == 0) {
            *mode = (pn_ace_dcw_mode)i;
            return 0;
        }
    return -1;
}

/* "1,2,3" -> codes (malloc'd) and their count; each 0 .. 63,999. 0 or -1 (an empty, junk or out-of-range one). */
static int parse_codes(const char *s, int **out, int *n)
{
    int cap = 1;
    for (const char *p = s; *p; p++)
        cap += *p == ',';
    int *c = malloc(sizeof(int) * (size_t)cap);
    int k = 0;
    for (const char *p = s; c;) {
        char *e;
        const long v = strtol(p, &e, 10);
        if (e == p || v < 0 || v >= PN_ACE_LM_CODES_ALLOWED || (*e && *e != ','))
            break;
        c[k++] = (int)v;
        if (!*e) {
            *out = c, *n = k;
            return 0;
        }
        p = e + 1;
    }
    free(c);
    return -1;
}

int pn_acestep_song_req_read(const jr_value *j, pn_acestep_song_req *r, int **codes)
{
    *codes = NULL;
    if (!j || jr_kind(j) != JR_OBJECT)
        return -1;
    const jr_value *v;
    const char *s = jr_as_string(jr_object_get(j, "dcw_mode"));
    if (s && pn_acestep_dcw_mode_parse(s, &r->sample.dcw.mode) != 0)
        return -1;
    if ((s = jr_as_string(jr_object_get(j, "audio_codes"))) && *s && parse_codes(s, codes, &r->n_codes) != 0)
        return -1;
    r->sample.dcw.scaler = (float)jr_as_number(jr_object_get(j, "dcw_scaler"), r->sample.dcw.scaler);
    r->sample.dcw.high_scaler = (float)jr_as_number(jr_object_get(j, "dcw_high_scaler"), r->sample.dcw.high_scaler);
    r->prompt.caption = jr_as_string(jr_object_get(j, "caption"));
    r->prompt.lyrics = jr_as_string(jr_object_get(j, "lyrics"));
    r->prompt.language = jr_as_string(jr_object_get(j, "vocal_language"));
    r->prompt.key = jr_as_string(jr_object_get(j, "keyscale"));
    r->prompt.time_sig = jr_as_string(jr_object_get(j, "timesignature"));
    r->prompt.duration_s = jr_as_number(jr_object_get(j, "duration"), 0);
    r->prompt.bpm = (int)jr_as_number(jr_object_get(j, "bpm"), 0);
    if ((v = jr_object_get(j, "seed")))
        r->lm.seed = r->sample.seed = (uint64_t)(int64_t)jr_as_number(v, 0);
    if ((v = jr_object_get(j, "thinking")))
        r->plan = jr_as_bool(v, true);
    r->sample.steps = (int)jr_as_number(jr_object_get(j, "inference_steps"), r->sample.steps);
    r->sample.shift = (float)jr_as_number(jr_object_get(j, "shift"), r->sample.shift);
    if (*codes)
        r->codes = *codes, r->plan = 0;
    return 0;
}

typedef struct {
    const char *stage;
    double t0;
} timing_t;

static int on_progress(const char *stage, int done, int total, void *user)
{
    timing_t *t = user;
    if (!t->stage || strcmp(t->stage, stage) != 0) {
        const double now = now_s();
        if (t->stage)
            fprintf(stderr, "moltra music: %s %.1f s\n", t->stage, now - t->t0);
        t->stage = stage, t->t0 = now;
    }
    (void)done, (void)total;
    return 0;
}

static int write_file(const char *path, const pn_bytes *b)
{
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(b->data, 1, b->len, f) == b->len;
    if (f)
        ok &= fclose(f) == 0;
    return ok ? 0 : -1;
}

static int run(const char *dir, const char *out, const char *fmt_name, const char *lyrics_file, pn_acestep_song_req *rq,
               int threads, int f32, char **lyrics_buf);

int pn_acestep_cli_main(int argc, char **argv)
{
    const char *dir = NULL, *out = NULL, *fmt_name = NULL, *lyrics_file = NULL;
    pn_acestep_song_req r;
    pn_acestep_song_defaults(&r);
    int threads = 0, f32 = 0;
    char *lyrics_buf = NULL, *req_buf = NULL;
    int *codes = NULL;
    jr_value *req = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        int used = 1;
        if (strcmp(a, "--no-plan") == 0)
            r.plan = 0, used = 0;
        else if (strcmp(a, "--f32") == 0)
            f32 = 1, used = 0;
        else if (!v)
            used = -1;
        else if (strcmp(a, "--request") == 0) {
            if (req || !(req_buf = slurp(v)) || !(req = jr_parse(req_buf)) ||
                pn_acestep_song_req_read(req, &r, &codes) != 0) {
                fprintf(stderr, "moltra music: cannot read the request %s\n", v);
                jr_free(req), free(req_buf), free(codes);
                return 2;
            }
        }
        else if (strcmp(a, "--model") == 0)
            dir = v;
        else if (strcmp(a, "--prompt") == 0)
            r.prompt.caption = v;
        else if (strcmp(a, "--lyrics") == 0)
            r.prompt.lyrics = v;
        else if (strcmp(a, "--lyrics-file") == 0)
            lyrics_file = v;
        else if (strcmp(a, "--duration") == 0)
            r.prompt.duration_s = atof(v);
        else if (strcmp(a, "--bpm") == 0)
            r.prompt.bpm = atoi(v);
        else if (strcmp(a, "--key") == 0)
            r.prompt.key = v;
        else if (strcmp(a, "--time-sig") == 0)
            r.prompt.time_sig = v;
        else if (strcmp(a, "--language") == 0)
            r.prompt.language = v;
        else if (strcmp(a, "--seed") == 0)
            r.lm.seed = r.sample.seed = strtoull(v, NULL, 10);
        else if (strcmp(a, "--steps") == 0)
            r.sample.steps = atoi(v);
        else if (strcmp(a, "--shift") == 0)
            r.sample.shift = (float)atof(v);
        else if (strcmp(a, "--dcw") == 0)
            used = pn_acestep_dcw_mode_parse(v, &r.sample.dcw.mode) == 0 ? 1 : -1;
        else if (strcmp(a, "--threads") == 0)
            threads = atoi(v);
        else if (strcmp(a, "--format") == 0)
            fmt_name = v;
        else if (strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0)
            out = v;
        else
            used = -1;
        if (used < 0) {
            fprintf(stderr, "moltra music: unknown or incomplete option %s\n", a);
            usage();
            jr_free(req), free(req_buf), free(codes);
            return 2;
        }
        i += used;
    }
    int rc = run(dir, out, fmt_name, lyrics_file, &r, threads, f32, &lyrics_buf);
    jr_free(req);
    free(req_buf);
    free(codes);
    free(lyrics_buf);
    return rc;
}

static int run(const char *dir, const char *out, const char *fmt_name, const char *lyrics_file, pn_acestep_song_req *rq,
               int threads, int f32, char **lyrics_buf)
{
    pn_acestep_song_req r = *rq;
    if (!dir || !out || !r.prompt.caption || !*r.prompt.caption) {
        usage();
        return 2;
    }
    if (r.prompt.duration_s != 0 && (r.prompt.duration_s < 10 || r.prompt.duration_s > 600)) {
        fprintf(stderr, "moltra music: --duration is 10 .. 600 s\n");
        return 2;
    }
    if (!fmt_name) {
        const char *dot = strrchr(out, '.');
        fmt_name = dot ? dot + 1 : "flac";
    }
    pn_audio_fmt fmt;
    if (pn_audio_fmt_parse(fmt_name, &fmt) != 0 || fmt == PN_AUDIO_PCM) {
        fprintf(stderr, "moltra music: format %s (wav, flac or mp3)\n", fmt_name);
        return 2;
    }
    if (lyrics_file && !(r.prompt.lyrics = *lyrics_buf = slurp(lyrics_file))) {
        fprintf(stderr, "moltra music: cannot read %s\n", lyrics_file);
        return 1;
    }
    double t = now_s();
    pn_acestep_model m;
    const pn_llama_view_format view = f32 ? PN_LLAMA_VIEW_F32 : PN_LLAMA_VIEW_BF16;
    if (pn_acestep_model_open(&m, dir, r.plan && !r.codes, threads, view) != 0)
        return 1;
    fprintf(stderr, "moltra music: load %.1f s\n", now_s() - t);
    timing_t tm = { NULL, now_s() };
    pn_acestep_song s;
    int rc = pn_acestep_song_make(&m, &r, &s, on_progress, &tm);
    if (rc == 0) {
        on_progress("done", 0, 0, &tm);
        fprintf(stderr, "moltra music: plan bpm %d, key %s, time %s, language %s, %.0f s, %d codes\n", s.plan.bpm,
                s.plan.keyscale ? s.plan.keyscale : "-", s.plan.timesig ? s.plan.timesig : "-",
                s.plan.language ? s.plan.language : "-", s.plan.duration_s, s.n_codes);
        pn_bytes b = { 0 };
        const pn_audio_enc_opts eo = { 0, fmt == PN_AUDIO_MP3 ? 320 : 0 };
        rc = pn_audio_encode(s.pcm, s.frames, s.channels, s.rate, fmt, &eo, &b) == 0 && write_file(out, &b) == 0 ? 0 : 1;
        fprintf(stderr, "moltra music: %s %zu frames at %d Hz -> %s\n", rc ? "FAILED writing" : "wrote", s.frames,
                s.rate, out);
        pn_bytes_free(&b);
        pn_acestep_song_free(&s);
    }
    pn_acestep_model_close(&m);
    return rc == 0 ? 0 : 1;
}
