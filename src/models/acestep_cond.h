/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_cond.h
 * @brief  The ACE-Step 1.5 condition encoder (`encoder.*` of the `acestep-dit` GGUF) on the DiT op table: the text
 *         projector (text encoder states 1024 -> 2048, no bias), the lyric encoder (lyric token embeddings 1024 ->
 *         2048 + bias, 8 bidirectional Qwen3 layers alternating sliding +-128 / full, final RMSNorm) and the timbre
 *         encoder (reference latents 64 -> 2048 + bias, 4 such layers, RMSNorm, first position kept), packed as
 *         [lyric rows][1 timbre row][text rows] (batch 1: every row valid). With no reference audio the timbre
 *         input is the first `timbre_fix_frame` frames of the model's silence latent.
 *
 * The lyric token embeddings are rows of the text encoder's token table (pn_ace_cond_lyric_lookup).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_COND_H
#define PN_ACESTEP_COND_H

#include "acestep_wload.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_ENC_MAX_LAYERS 16

typedef struct {
    pn_dit_buf *in_norm, *post_norm;
    pn_ace_attn_w at;
    pn_dit_weight gate, up, down;
    int sliding;
} pn_ace_enc_layer;

typedef struct {
    int n_layers, in_dim;
    pn_dit_weight embed;  /* in_dim -> hidden, with bias */
    pn_ace_enc_layer layer[PN_ACE_ENC_MAX_LAYERS];
    pn_dit_buf *norm;
} pn_ace_encoder;

typedef struct pn_ace_cond {
    const pn_dit_ops *ops;
    int hidden, inter, heads, kv_heads, head_dim, window, text_dim, timbre_dim, timbre_frames;
    float eps, rope_theta;
    pn_ace_encoder lyric, timbre;
    pn_dit_weight text_proj;  /* text_dim -> hidden, no bias */
    pn_ace_encoder detok;     /* detokenizer: embed hidden -> hidden, 2 layers, norm */
    pn_dit_weight fsq_out;    /* tokenizer.quantizer.project_out: FSQ values -> hidden */
    pn_dit_weight detok_out;  /* detokenizer.proj_out: hidden -> latent_ch */
    float *special;           /* detokenizer.special_tokens [pool][hidden], host */
    pn_ace_encoder tok;       /* tokenizer.attention_pooler (edit modes, has_tok): embed, layers, norm */
    pn_dit_weight tok_proj;   /* tokenizer.audio_acoustic_proj: latent_ch -> hidden */
    pn_dit_weight tok_in;     /* tokenizer.quantizer.project_in: hidden -> FSQ values */
    float *tok_cls;           /* tokenizer.attention_pooler.special_token [hidden], host */
    int has_tok;
    int pool, latent_ch;
    const float *silence;     /* [silence_frames][timbre_dim], in the GGUF */
    int silence_frames;
    pn_ace_owner own;
} pn_ace_cond;

/** Load from an opened `acestep-dit` GGUF (kept open while used). 0, or -1 with a stderr line. */
int pn_ace_cond_load(pn_ace_cond *c, pn_gguf_file *f, const pn_dit_ops *ops);
void pn_ace_cond_free(pn_ace_cond *c);

/** Rows of the text encoder's `token_embd.weight` for ids[0 .. n) into out[n][dim] (f32). 0, or -1 (bad id). */
int pn_ace_cond_lyric_lookup(pn_gguf_file *te, const int *ids, int n, int dim, float *out);

/**
 * The encoder layer stack + final norm of `e` on h[rows][hidden] (already embedded; h is overwritten): attention and
 * RoPE positions restart every `group` rows (0 = one sequence). Result into out[rows][hidden] (host). 0 or -1.
 */
int pn_ace_cond_layers(const pn_ace_cond *c, const pn_ace_encoder *e, pn_dit_buf *h, int rows, int group, float *out);

/**
 * The FSQ tokenizer: latents[T][latent_ch] (25 Hz, padded with the silence latent to a multiple of pool) -> one code
 * per pool frames into codes[(T + pool - 1) / pool]: audio_acoustic_proj, embed_tokens, the CLS token first, the
 * pooler layers + norm per group of pool + 1 rows, project_in on the CLS row, the quantizer. Returns the codes, or -1
 * (no tokenizer in the file).
 */
int pn_ace_cond_tokenize(const pn_ace_cond *c, const float *latents, int T, int *codes);

/** Rows of the packed condition for these lengths: lyric + 1 + text. */
int pn_ace_cond_rows(int n_text, int n_lyric);

/**
 * Detokenize LM codes (0 .. 63,999) into hints[n * pool][latent_ch] (25 Hz latents): FSQ values, project_out, embed,
 * + special_tokens per patch, the 2 layers over each code's `pool` patches, norm, proj_out. `dump` gets
 * "detok_output". 0, or -1 (bad code).
 */
int pn_ace_cond_detok(const pn_ace_cond *c, const int *codes, int n, float *hints, pn_ace_dump_fn dump, void *user);

/**
 * Context latents ctx[T][2 * latent_ch]: per frame the source (hints[t] while t < n_hints, else the silence latent's
 * frame t - n_hints; hints NULL = silence only) then the chunk mask (1: every frame generated). 0 or -1 (T beyond the
 * silence latent).
 */
int pn_ace_cond_context(const pn_ace_cond *c, const float *hints, int n_hints, int T, float *ctx);

/**
 * Encode: text[n_text][text_dim] (the text encoder's final states), lyric[n_lyric][text_dim] (lyric token
 * embeddings), timbre[n_timbre][timbre_dim] (reference latents; NULL = the silence default) -> out[rows][hidden],
 * rows = pn_ace_cond_rows(n_text, n_lyric). All host. `dump` (may be NULL) gets "lyric_out", "timbre_out",
 * "text_proj_out" and "enc_hidden". 0 or -1.
 */
int pn_ace_cond_encode(const pn_ace_cond *c, const float *text, int n_text, const float *lyric, int n_lyric,
                       const float *timbre, int n_timbre, float *out, pn_ace_dump_fn dump, void *user);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_COND_H */
