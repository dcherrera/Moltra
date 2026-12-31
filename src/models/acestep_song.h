/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_song.h
 * @brief  One ACE-Step 1.5 song end to end on the CPU: the model directory (DiT, text encoder, VAE, LM; each a GGUF or
 *         its kept .ingot), the LM's plan (unless plan is off: DiT-only, 30 s by default), the DiT's latents, the
 *         VAE, the -1 dBFS post-process -> interleaved 48 kHz stereo f32. Progress by stage: "plan", "encode",
 *         "diffuse", "decode"; a nonzero return from the callback stops the song.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_SONG_H
#define PN_ACESTEP_SONG_H

#include "acestep.h"
#include "acestep_lm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_DIT_FILE "acestep-v15-turbo.gguf"
#define PN_ACE_TE_FILE "qwen3-embedding-0.6B.gguf"
#define PN_ACE_VAE_FILE "oobleck-vae.gguf"
#define PN_ACE_LM_FILE "acestep-5Hz-lm-1.7B.gguf"
#define PN_ACE_DEFAULT_DURATION 30.0  /* DiT-only, when none is given */
#define PN_ACE_LM_MAX_SEQ 6144        /* prompt (lyrics up to 2,048 ids) + 3,000 codes of a 10-minute song */
#define PN_ACE_REF_MAX_S 30           /* seconds of a timbre reference the encoder reads */

/** The whole model: the DiT side, the VAE and (optional) the LM. */
typedef struct {
    pn_acestep core;
    pn_gguf_file *lm_f;   /* NULL: no planner */
    pn_ace_lm lm;
} pn_acestep_model;

/** Open dir/<file> for the four parts (a .gguf, else its .gguf.ingot); with_lm 0 skips the LM; fmt: the text
 *  encoder's and the LM's matrices F32 (the oracle) or BF16 (the product: half the memory). 0 or -1. */
int pn_acestep_model_open(pn_acestep_model *m, const char *dir, int with_lm, int threads, pn_llama_view_format fmt);
/** pn_acestep_model_open with the DiT side, the text encoder and the VAE on `be` (NULL: the CPU); the LM stays on
 *  the CPU. */
int pn_acestep_model_open_on(pn_acestep_model *m, const char *dir, int with_lm, int threads, pn_llama_view_format fmt,
                             const pn_ace_backend *be);
void pn_acestep_model_close(pn_acestep_model *m);

typedef struct {
    pn_ace_prompt_in prompt;  /* caption, lyrics ("" = instrumental), language, key, time signature, bpm, duration */
    int plan;                 /* 1: the LM plans (needs the LM); 0: DiT-only */
    const int *codes;         /* given 5 Hz codes (0 .. 63,999): the DiT uses them and no LM runs; NULL: none */
    int n_codes;
    pn_ace_lm_opts lm;
    pn_ace_sample_opts sample;
    int vae_chunk, vae_overlap;  /* 0: the defaults */
    pn_ace_mode mode;            /* edit modes need the VAE encoder; they run without the planner */
    const float *src;            /* cover / repaint: the source song, interleaved stereo at 48 kHz */
    size_t src_n;                /* its frames */
    double start_s, end_s;       /* repaint: the region (end < 0: the source end; past an end: extend) */
    float strength;              /* cover: the share of the steps on the source, 0 .. 1 (0 = 1) */
    const float *ref;            /* a reference song for the timbre (interleaved, 48 kHz; up to 30 s used), or NULL */
    size_t ref_n;
} pn_acestep_song_req;

/** Defaults: plan on, LM and sampler defaults, seed 0. */
void pn_acestep_song_defaults(pn_acestep_song_req *r);

/**
 * Set the edit task by name (NULL / "text2music", "cover", "repaint", "extend") on r (r->src, src_n, start_s, end_s,
 * strength already set; end_s <= 0 = the source end). Extend regenerates from the source end to duration_s. 0, or -1
 * with the reason in err.
 */
int pn_acestep_song_task(pn_acestep_song_req *r, const char *task, double duration_s, char *err, size_t err_cap);

struct jr_value;

/**
 * Fields of an acestep.cpp request JSON (`moltra music --request`) into r: caption, lyrics, vocal_language, keyscale,
 * timesignature, duration, bpm, seed, thinking, inference_steps, shift, dcw_mode / dcw_scaler / dcw_high_scaler, and
 * audio_codes (the reference LM's codes: they turn the plan off). *codes gets them malloc'd (NULL without); strings
 * stay owned by j. 0, or -1 (not an object, a bad code, an unknown DCW mode).
 */
int pn_acestep_song_req_read(const struct jr_value *j, pn_acestep_song_req *r, int **codes);

/** "off", "low", "high", "double" or "pix" into *mode. 0 or -1. */
int pn_acestep_dcw_mode_parse(const char *name, pn_ace_dcw_mode *mode);

typedef struct {
    float *pcm;             /* interleaved [frames][channels] */
    size_t frames;
    int channels, rate;
    pn_ace_lm_meta plan;    /* the fields the song was made with (the LM's fill when planned) */
    int *codes, n_codes;    /* the LM's codes (NULL when DiT-only) */
    double gain;            /* the post-process gain */
} pn_acestep_song;

typedef int (*pn_acestep_progress_fn)(const char *stage, int done, int total, void *user);

/** Make one song into `out` (free with pn_acestep_song_free). 0, -1 (with a stderr line) or -2 (stopped). */
int pn_acestep_song_make(pn_acestep_model *m, const pn_acestep_song_req *r, pn_acestep_song *out,
                         pn_acestep_progress_fn progress, void *user);
void pn_acestep_song_free(pn_acestep_song *s);

/** `moltra music` (argv[0] = "music"): exit code 0, 1 (failed) or 2 (usage). */
int pn_acestep_cli_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_SONG_H */
