/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep.h
 * @brief  ACE-Step 1.5 turbo, a song on the CPU op tables: the caption and lyric prompts, the text
 *         encoder, the condition encoder, the context (LM codes detokenized, or silence), the turbo sampler -> the
 *         clean latent x0 [T][64] at 25 Hz. T = 5 per code, the source's frames (cover, repaint), else
 *         int(duration * 25), rounded up to the DiT patch (the C reference's rule), so an odd length runs one more
 *         frame. Edit modes per acestep_modes.h. Then the Oobleck VAE (x1920: 48 kHz stereo) and the song
 *         post-process (peak at -1 dBFS) in acestep_audio.c.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_H
#define PN_ACESTEP_H

#include "acestep_cond.h"
#include "acestep_dit.h"
#include "acestep_modes.h"
#include "acestep_prompt.h"
#include "acestep_sample.h"
#include "acestep_te.h"
#include "acestep_vae.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_CAPTION_MAX_TOKENS 256
#define PN_ACE_LYRIC_MAX_TOKENS 2048
#define PN_ACE_FRAMES_PER_SECOND 25
#define PN_ACE_FRAMES_PER_CODE 5
#define PN_ACE_VAE_CHUNK 1024     /* latent frames per VAE tile (the C reference's CLI default) */
#define PN_ACE_VAE_OVERLAP 64     /* frames decoded and discarded on each side of a tile */
#define PN_ACE_PEAK_DBFS (-1.0)   /* the song's peak after the post-process */
#define PN_ACE_SAMPLE_RATE 48000

/** One song request (DiT side). */
typedef struct {
    pn_ace_prompt_in prompt;  /* from_codes is set from `codes` */
    const int *codes;         /* the LM's 5 Hz codes (0 .. 63,999), or NULL: text2music from silence */
    int n_codes;
    pn_ace_sample_opts sample;
    pn_ace_mode mode;         /* PN_ACE_TEXT2MUSIC (codes or silence), PN_ACE_COVER, PN_ACE_REPAINT */
    const float *src;         /* cover / repaint: the source's latents [n_src][64] (VAE-encoded); T = n_src */
    int n_src;
    int region0, region1;     /* repaint: latent frames [region0, region1) regenerate, the rest is the source */
    float strength;           /* cover: the share of the steps on the source (then silence and text2music); 0 = 1 */
    const float *timbre;      /* a reference's latents [n_timbre][64] for the timbre encoder, or NULL (silence) */
    int n_timbre;
} pn_acestep_req;

/** Where the parts run (pn_ace_backend_cuda fills one for a die); a NULL member is the CPU. */
typedef struct {
    const pn_dit_ops *dit;   /* the DiT, the condition encoder and the detokenizer: their weights move into it */
    const pn_voc_ops *vae;   /* the Oobleck VAE */
    /* the text encoder (loaded as a lazy view) moved onto the same accelerator: 0 or -1 */
    int (*te_attach)(pn_model *te);
    /* the 5 Hz LM (a lazy view) moved onto it with its head, two KV sets resident (the CFG rows): 0 or -1 */
    int (*lm_attach)(pn_model *lm);
    int vae_chunk;           /* the VAE tile in latent frames when the request gives none (0: PN_ACE_VAE_CHUNK) */
    /* free what the accelerator's tables keep for reuse, after the diffusion and after the decode (the next part
     * runs on another table); NULL: nothing */
    void (*trim)(void);
    /* the accelerator's memory after a stage (`stage` names it), on stderr; NULL: nothing */
    void (*note)(const char *stage);
    /* the accelerator's last error into err (1), or 0 when there is none; NULL: none */
    int (*take_error)(char *err, size_t cap);
} pn_ace_backend;

typedef struct pn_acestep {
    pn_gguf_file *dit_f, *te_f, *vae_f;  /* vae_f: NULL until pn_acestep_open_vae */
    pn_ace_dit dit;
    pn_ace_cond cond;
    pn_ace_te te;
    pn_ace_vae vae;
    pn_ace_backend be;                   /* all NULL: the CPU */
} pn_acestep;

/** Open the DiT GGUF (acestep-dit) and the text encoder GGUF (qwen3) on the CPU (threads 0 = all); te_fmt: the text
 *  encoder's matrices F32 (the oracle) or BF16. 0 or -1. */
int pn_acestep_open(pn_acestep *a, const char *dit_path, const char *te_path, int threads, pn_llama_view_format te_fmt);

/** pn_acestep_open on the backend `be` (NULL: the CPU); pn_acestep_open_vae then puts the VAE on be->vae. */
int pn_acestep_open_on(pn_acestep *a, const char *dit_path, const char *te_path, int threads,
                       pn_llama_view_format te_fmt, const pn_ace_backend *be);

/** Fill `be` for CUDA die `die` (the DiT side keeps its BF16 weights as stored). 0, or -1 with the reason in err
 *  (no CUDA build, no device, kernels missing). */
int pn_ace_backend_cuda(int die, pn_ace_backend *be, char *err, size_t err_cap);

/** 1 when the model's DiT side runs on an accelerator. */
int pn_acestep_on_die(const pn_acestep *a);
void pn_acestep_close(pn_acestep *a);

/** Latent frames the request runs (see the file comment), or -1 (no length, or beyond the silence latent). */
int pn_acestep_frames(const pn_acestep *a, const pn_acestep_req *r);

/**
 * The song's clean latent into x0[pn_acestep_frames][64]. `on_step` gets the sampler's steps (nonzero cancels),
 * `dump` every named stage: "text_hidden", "lyric_embed", the condition encoder's, "detok_output", "context" and the
 * sampler's / DiT's. PN_DIFF_OK, PN_DIFF_CANCELLED or PN_DIFF_ERROR.
 */
int pn_acestep_latents(pn_acestep *a, const pn_acestep_req *r, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser);

/** Add the Oobleck VAE (`oobleck-vae` GGUF or its .ingot) to an opened model; its latent width must match. 0 or -1. */
int pn_acestep_open_vae(pn_acestep *a, const char *vae_path, int threads);

/** Drop the VAE (pn_acestep_close does it too). */
void pn_acestep_close_vae(pn_acestep *a);

/** Audio frames (per channel) the VAE makes from T latent frames (0 without a VAE). */
size_t pn_acestep_samples(const pn_acestep *a, int T);

/**
 * Decode x0[T][64] into planar audio[audio_ch][pn_acestep_samples] in overlap-discard tiles (chunk / overlap 0 =
 * PN_ACE_VAE_CHUNK / PN_ACE_VAE_OVERLAP); `dump` gets "vae_audio" (the raw decoder output). `cancel` is asked
 * before each tile. 0, -1 or -2 (cancelled).
 */
int pn_acestep_decode(pn_acestep *a, const float *x0, int T, int chunk, int overlap, float *audio,
                      int (*cancel)(void *), void *user, pn_ace_dump_fn dump, void *duser);

/** After `stage` on the backend: its memory noted, its error logged. An op that failed there left its output
 *  unwritten, so the stage failed even when it returned 0: rc, or -1 for such an error. */
int pn_acestep_be_check(const pn_acestep *a, const char *stage, int rc);

/** The song post-process: planar audio -> interleaved pcm[frames * channels], peak at PN_ACE_PEAK_DBFS (silence
 *  left alone). Returns the gain applied. */
double pn_acestep_post(const float *audio, int channels, size_t frames, float *pcm);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_H */
