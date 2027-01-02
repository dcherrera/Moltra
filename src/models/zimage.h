/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage.h
 * @brief  Z-Image (S3-DiT text-to-image): the model struct and its entry points: load one GGUF
 *         (DiT + text encoder + VAE), encode a prompt, run the DiT, decode latents, sample an image.
 *
 * @status None
 * @issues None
 * @todo   None
 */

/*
 * The orchestration is written once over the DiT op table (pn_dit_ops.h) and the VAE op extension
 * below; only the op backend differs per target. Activations are f32. The text encoder is the
 * dense Qwen3 decoder (llama.c) through an in-memory view of the file's `te` tensors, run through
 * its first `zimage.te.block_count` layers with every row out, no final norm.
 */
#ifndef PN_ZIMAGE_H
#define PN_ZIMAGE_H

#include <stddef.h>
#include <stdint.h>

#include "../diffusion/pn_dit_ops.h"
#include "../diffusion/pn_diff_sched.h"
#include "../formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ZIM_MAX_BLOCKS 64
#define ZIM_VAE_LEVELS 4
#define ZIM_VAE_MAX_RES 4   /* resnets per level (layers_per_block + 1 in the decoder) */

/** Text-encoder weight format at load: F32 (the oracle: f32 math on the stored bf16 values) or Q8_0. */
typedef enum { ZIM_TE_F32 = 0, ZIM_TE_Q8_0 = 1 } zim_te_format;

/** VAE ops (Z-Image's extension of the DiT op table). Activations are planar [C][H][W]. */
typedef struct zim_vae_ops {
    /** y = GroupNorm(x) * gamma + beta, `groups` groups over C channels of hw values; then SiLU if silu. */
    int (*group_norm)(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma, const pn_dit_buf *beta,
                      int c, size_t hw, int groups, float eps, int silu);
    /**
     * y[w.out][ho][wo] = conv(x[c][h][w]) with a k x k kernel (w: out x c*k*k, (c, ky, kx) order, bias),
     * stride s, zero padding top / left / bottom / right. ho, wo follow from the padding.
     */
    int (*conv2d)(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int c, int h, int wd, int k,
                  int s, int pt, int pl, int pb, int pr);
    /** y[c][2h][2w] = nearest 2x upsample of x[c][h][w]. */
    int (*upsample2x)(void *be, pn_dit_buf *y, const pn_dit_buf *x, int c, int h, int w);
    /** y[cols][rows] = x[rows][cols]^T. */
    int (*transpose)(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int cols);
} zim_vae_ops;

/** The CPU VAE ops (thread count shared with pn_dit_ops_cpu). */
const zim_vae_ops *zim_vae_ops_cpu(void);
/** The CUDA VAE ops, on the die pn_dit_ops_cuda picked (zimage_ops_cuda.c); NULL without CUDA or before it. */
const zim_vae_ops *zim_vae_ops_cuda(void);
/** Test hook: im2col floats per conv chunk (0 = the default 16M); results do not depend on it. */
void zim_vae_cpu_set_chunk_floats(size_t n);
/** The same for the CUDA VAE ops (a no-op without CUDA). */
void zim_vae_cuda_set_chunk_floats(size_t n);
struct pn_model;
/** Move a text encoder on a lazy Q8_0 view (zim_te_load) to the die of the CUDA tables, on their context: its
 *  layers only (no head), the hidden rows then run there. 0, or -1 (without CUDA, or the upload failed). */
int zim_te_cuda_attach(struct pn_model *te);

/** What a model holds (the k80-stage layout splits one image across two processes, spec 7c/7e). */
typedef enum {
    ZIM_ROLE_FULL = 0,   /* text encoder, DiT and VAE */
    ZIM_ROLE_STAGE = 1,  /* the text encoder and the VAE only: it encodes prompts and images and decodes latents */
    ZIM_ROLE_DIT = 2,    /* the DiT only: its prompts, inits and latents go to a stage (zim_set_stage) */
} zim_role;

/** A stage another process runs, as a DiT-role model calls it. Each 0 or -1. */
typedef struct {
    /* caption features of a prompt: rows malloc'd [n][cap_dim] */
    int (*encode)(void *ctx, const char *prompt, float **rows, int *n);
    /* planar RGB [3][h][w] in [-1, 1] -> latent [ch][h / 8][w / 8] */
    int (*vae_encode)(void *ctx, const float *planar, int h, int w, int ch, float *latent);
    /* latent [ch][lh][lw] -> planar RGB [3][8 lh][8 lw] */
    int (*vae_decode)(void *ctx, const float *latent, int ch, int lh, int lw, float *planar);
    void *ctx;
} zim_stage;

/** One transformer block (refiner or main). Norm gammas are backend buffers. */
typedef struct {
    pn_dit_weight q, k, v, o, w1, w2, w3, ada;   /* ada.data NULL: no modulation (context refiner) */
    pn_dit_buf *norm_q, *norm_k, *an1, *an2, *fn1, *fn2;
} zim_block;

/** One VAE resnet: GN, conv, GN, conv, optional 1x1 shortcut (shortcut.data NULL: identity). */
typedef struct {
    pn_dit_buf *n1g, *n1b, *n2g, *n2b;
    pn_dit_weight c1, c2, shortcut;
    int cin, cout;
} zim_resnet;

/** The VAE mid-block attention (single head over the latent's pixels). */
typedef struct {
    pn_dit_buf *ng, *nb;
    pn_dit_weight q, k, v, o;
} zim_vae_attn;

/** The VAE encoder (image-to-image, inpaint): conv_in, down levels (resnets, stride-2 conv), mid, out. */
typedef struct {
    pn_dit_weight conv_in, conv_out, down_conv[ZIM_VAE_LEVELS];
    zim_resnet mid[2], down[ZIM_VAE_LEVELS][ZIM_VAE_MAX_RES];
    zim_vae_attn mid_attn;
    pn_dit_buf *norm_out_g, *norm_out_b;
    int n_res;                /* resnets per encoder level (layers_per_block) */
} zim_vae_enc;

/** The VAE (decoder, and the encoder when the file has it). */
typedef struct {
    pn_dit_weight conv_in, conv_out, up_conv[ZIM_VAE_LEVELS];
    zim_resnet mid[2], up[ZIM_VAE_LEVELS][ZIM_VAE_MAX_RES];
    zim_vae_attn mid_attn;
    pn_dit_buf *norm_out_g, *norm_out_b;
    zim_vae_enc enc;
    int has_encoder;
    int ch[ZIM_VAE_LEVELS];   /* block_out_channels */
    int n_res;                /* resnets per decoder level */
    int latent_ch, out_ch, groups;
    float scaling, shift, eps;
} zim_vae;

typedef struct pn_model pn_model;
typedef struct ft_tokenizer ft_tokenizer;

/** The model. */
typedef struct zim_model {
    pn_gguf_file *gguf;
    int owns_gguf;               /* zim_close closes gguf */
    const pn_dit_ops *ops;
    const zim_vae_ops *vops;
    /* DiT config */
    int dim, n_layers, n_refiners, heads, head_dim, in_ch, patch, cap_dim, ffn, seq_multi;
    int axes_dims[3];
    float theta, t_scale, eps, qk_eps, final_eps;
    /* DiT weights */
    pn_dit_weight x_emb, cap_lin, t_mlp0, t_mlp2, final_ada, final_lin;
    pn_dit_buf *cap_norm;
    float *x_pad, *cap_pad;      /* host rows of dim floats */
    zim_block noise_ref[2], ctx_ref[2], layers[ZIM_MAX_BLOCKS];
    zim_vae vae;
    /* sampler */
    float sched_shift;
    int steps;
    /* text encoder */
    int te_layers, te_hidden, max_prompt_tokens;
    char *prompt_prefix, *prompt_suffix;
    ft_tokenizer *tok;
    pn_model *te;                /* loaded on demand (zim_te_load), NULL otherwise */
    zim_te_format te_format;
    int dit_q8;                  /* DiT matrices quantised to Q8_0 at load (the q8 profiles) */
    /* owned host copies of every bf16 vector converted at load (freed at close) */
    void **owned;
    int n_owned, cap_owned;
    pn_dit_buf **bufs;
    int n_bufs, cap_bufs;
    /* weights moved into the backend (ops->weight_upload), freed at close */
    pn_dit_weight **dev_w;
    int n_dev_w, cap_dev_w;
    /* block tap (zim_dit_set_tap), NULL when off */
    int (*tap)(void *user, const char *name, const float *v, int rows, int cols);
    void *tap_user;
    int sdcpp_compat;            /* zim_dit_set_sdcpp_compat: round as stable-diffusion.cpp does (G1a compares only) */
    zim_role role;
    const zim_stage *stage;      /* a DiT-role model's stage (zim_set_stage), NULL otherwise */
} zim_model;

/** A tensor's bytes (a coded file: decoded in place first), or NULL; release gives a coded tensor's memory back. */
const void *zim_tensor_acquire(zim_model *m, const char *name);
void zim_tensor_release(zim_model *m, const char *name);

/** True when the GGUF is a Z-Image file (general.architecture "zimage"). */
int zim_is_zimage_gguf(pn_gguf_file *gguf);

/**
 * Open a Z-Image GGUF and map its DiT and VAE (the text encoder loads on demand). Weights stay
 * in their stored format; the CPU backend decodes each GEMM's rows to f32 as it runs.
 *
 * @return the model, or NULL with a stderr line naming the missing tensor or bad shape
 */
zim_model *zim_open(const char *path, zim_te_format te_format);
/** The same over an open GGUF; with owns_gguf, zim_close (and a failed load) closes it. */
zim_model *zim_from_gguf(pn_gguf_file *gguf, zim_te_format te_format, int owns_gguf);
/**
 * The q8 profile: as zim_open, with every DiT matrix whose rows are a multiple of 32 quantised to
 * Q8_0 at load (the reference quantiser, one tensor at a time; the bf16 pages are only read) and
 * the text encoder as Q8_0. The VAE stays as stored (f32 math).
 */
zim_model *zim_open_q8(const char *path);
/**
 * Open on an op backend (NULL, NULL: the CPU). dit_q8 = the q8 profile's DiT. A backend with weight_upload
 * gets every matrix as it loads (quantised first when dit_q8) and no host copy is kept.
 */
zim_model *zim_open_ops(const char *path, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                        const zim_vae_ops *vops);
/** zim_open_ops over an open GGUF (owns_gguf as zim_from_gguf). */
zim_model *zim_from_gguf_ops(pn_gguf_file *gguf, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                             const zim_vae_ops *vops, int owns_gguf);
/** 1 when the model runs on the CUDA tables (its DiT and VAE on a die). */
int zim_on_die(const zim_model *m);
/** 1 when the text encoder stays loaded between prompts. PN_ZIMAGE_TE_RESIDENT=1 / 0 decides; unset: on the die
 *  yes (k80-die-q8: reloading it costs ~160 s an image on the bank host), on the CPU no (its memory goes back). */
int zim_te_resident(const zim_model *m);
/** The most pixels one image may have on this model, or 0 for no limit of its own. A whole model on one K80 die
 *  (measured, 12 GB): 512x512 with the text encoder resident, 1024x1024 with it unloaded after each prompt. */
long zim_max_pixels(const zim_model *m);
/** zim_from_gguf_ops holding only what `role` needs: a stage skips the DiT, a DiT role the VAE. */
zim_model *zim_from_gguf_role(pn_gguf_file *gguf, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                              const zim_vae_ops *vops, int owns_gguf, zim_role role);
/** The role PN_ZIMAGE_ROLE names ("stage", "dit"; anything else or unset: full), for pn_load. */
zim_role zim_role_from_env(void);
/** Give a DiT-role model its stage (kept by pointer; NULL clears). 0, or -1 for another role. */
int zim_set_stage(zim_model *m, const zim_stage *stage);
/** The stage a DiT-role model without its own uses (serve sets it from PN_ZIMAGE_STAGE; kept by pointer). */
void zim_set_default_stage(const zim_stage *stage);
/** A model's stage: its own, else the default (a DiT role only; NULL otherwise). */
const zim_stage *zim_stage_of(const zim_model *m);
void zim_close(zim_model *m);

/** Tokenize `prompt` through the model's template: prefix + prompt + suffix, specials as single ids. */
int zim_te_tokenize(zim_model *m, const char *prompt, uint32_t **ids, int *n);

/** Load / free the text encoder (F32 or Q8_0 copies of its layers). With the CUDA tables it goes to their die
 *  (Q8_0; the host holds one layer at a time while it uploads, then the embedding table only);
 *  PN_ZIMAGE_TE=cpu keeps it on the CPU. 0 or -1. */
int zim_te_load(zim_model *m);
void zim_te_unload(zim_model *m);

/**
 * Caption features of a prompt: rows [n][te_hidden] (malloc'd) = the encoder's last run layer's
 * output, all positions. Loads the encoder if needed. 0 or -1.
 */
int zim_te_encode(zim_model *m, const char *prompt, float **feats, int *n);

/**
 * One DiT forward: the model's raw output (before the sampler's sign flip) for latent
 * x[in_ch][lh][lw] at noise level sigma, caption features cap[n_cap][cap_dim]. 0 or -1.
 */
int zim_dit_forward(zim_model *m, const float *x, int lh, int lw, float sigma, const float *cap, int n_cap,
                    float *out);

/**
 * Block tap for per-block compares: during each zim_dit_forward, fn gets a host copy of every block output,
 * named as stable-diffusion.cpp's Z-Image graph cuts (GROUP.OUTPUT): prelude.t_emb [1][256], prelude.txt
 * [n_cap][dim] and prelude.img [n_img][dim] (embedded, before padding), context_refiner.I.txt [capP][dim],
 * noise_refiner.I.img [imgP][dim], prelude.txt_img and layers.I.txt_img [capP + imgP][dim]. Nonzero from fn
 * stops the forward (it returns -1). fn NULL turns it off.
 */
void zim_dit_set_tap(zim_model *m, int (*fn)(void *user, const char *name, const float *v, int rows, int cols),
                     void *user);

/**
 * stable-diffusion.cpp compat, for the G1a compares against its references only (off by default: exact).
 * sd.cpp keeps x_embedder and final_layer.adaLN_modulation.1 as stored bf16, so ggml rounds their inputs to
 * bf16; on, the forward rounds the same two (the patches and silu(adaln), nearest even).
 */
void zim_dit_set_sdcpp_compat(zim_model *m, int on);

/** Decode a latent [latent_ch][lh][lw] to planar RGB [3][8 lh][8 lw] in [-1, 1] (unclamped). 0 or -1. */
int zim_vae_decode(zim_model *m, const float *latent, int lh, int lw, float *rgb);

/** Per-step observer: the latent after step `done` of `total` (1-based); nonzero cancels. */
typedef int (*zim_step_fn)(int done, int total, const float *latent, size_t n, void *user);

/** A text-to-image request. */
typedef struct {
    const float *cap;            /* caption features [n_cap][cap_dim] */
    int n_cap;
    int width, height;           /* multiples of 16 */
    uint64_t seed;
    const float *noise;          /* optional initial latent (overrides the seed), latent-sized */
    const float *init;           /* image-to-image / inpaint: the encoded init latent (zim_vae_encode), or NULL */
    double strength;             /* (0, 1]: the share of the schedule run from the noised init (double, as diffusers) */
    const float *mask;           /* inpaint: latent-sized [lh][lw], 1 = repaint, 0 = keep; NULL = none */
    zim_step_fn on_step;
    void *user;
} zim_sample_req;

/**
 * Sample: the initial noise (seeded Philox, or req->noise), the Euler loop over the shifted flow
 * table, the decoded image. latent_out (optional) gets the final latent. Returns 0, -2 when
 * cancelled, -1 on error.
 */
int zim_sample(zim_model *m, const zim_sample_req *req, float *latent_out, uint8_t *rgb_out);

/**
 * One text-to-image step from a given latent (G1a's per-step gate): x, the latent before schedule step k (e.g. the
 * reference's lat_k), to out, the latent after it, through zim_sample's own loop. req->cap / n_cap / width / height
 * are used; noise, seed, init, mask and on_step are not. 0 or -1.
 */
int zim_sample_step(zim_model *m, const zim_sample_req *req, int k, const float *x, float *out);

/** Encode planar RGB [3][h][w] in [-1, 1] to the latent [latent_ch][h / 8][w / 8] (the mean, scaled). 0 or -1. */
int zim_vae_encode(zim_model *m, const float *rgb, int h, int w, float *latent);

/**
 * The first schedule step image-to-image runs, diffusers' rule over its steps + 1 timesteps:
 * int(max(T - T * strength, 0)) with T = steps + 1, computed in double. strength 1 -> 0.
 */
int zim_img2img_start(const zim_model *m, double strength);

/** A full-size repaint mask (h x w, nonzero = repaint) at latent size: pixel (8i, 8j) (nearest), as 1 or 0. */
void zim_mask_to_latent(const uint8_t *mask, int w, int h, float *out);

/**
 * Paste the init image back outside the repaint mask (rgb, init: packed h x w x 3; mask: h x w, nonzero =
 * repainted): kept pixels are the init's bytes; inside the mask, within `feather` pixels (chessboard
 * distance) of a kept pixel, the result blends toward the init.
 */
void zim_inpaint_paste(uint8_t *rgb, const uint8_t *init, const uint8_t *mask, int w, int h, int feather);

/** The model's sigma table (shift, steps from the file). 0 or -1. */
int zim_sigmas(const zim_model *m, pn_diff_sigmas *out);

/** `moltra image ...` (argv[0] = "image"). */
int pn_zimage_cli_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_ZIMAGE_H */
