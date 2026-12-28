/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife.h
 * @brief  RIFE 4.25 (IFNet) op table: the image ops the frame-interpolation forward is written in,
 *         behind one struct of function pointers so the same model code runs on every backend.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Conventions (every backend):
 *   - Activations are f32, channel-first, one image: [C][H][W]. A pointer is backend memory (host on
 *     the CPU, device on a GPU); pointer arithmetic selects channels, so a channel concat is the
 *     producers writing into consecutive slices of one buffer (no copies).
 *   - conv weights [C_out][C_in][3][3], ConvTranspose weights [C_in][C_out][4][4] (torch layouts),
 *     bias [C_out]. Element ops round every product before its add and use the formulas below, so
 *     backends agree bit for bit on everything but the GEMM sums, whose order is the backend's.
 *   - Flow is 2 channels (x then y) in pixels of the image it warps.
 *   - Every op returns 0, or -1 on bad arguments or a backend failure.
 */
#ifndef PN_MODELS_RIFE_H
#define PN_MODELS_RIFE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_RIFE_LEAKY_SLOPE 0.2f

/** A 3x3 convolution, padding 1, stride 1 or 2: out side = (in + 1) / stride for stride 2. */
typedef struct {
    int c_in, h, w, c_out, stride;
    int leaky;  /* nonzero: LeakyReLU(0.2) on the output */
} pn_rife_conv;

/** A ConvTranspose 4x4, stride 2, padding 1: [C_in][h][w] -> [C_out][2h][2w]. */
typedef struct {
    int c_in, h, w, c_out;
} pn_rife_convt;

typedef struct pn_rife_ops {
    const char *name;
    void *backend;

    /** n floats of backend memory, zeroed; NULL on failure. */
    float *(*alloc)(void *be, size_t n);
    void (*free_buf)(void *be, float *p);
    int (*upload)(void *be, float *dst, const float *src, size_t n);
    int (*download)(void *be, float *dst, const float *src, size_t n);
    /** dst[0 .. n) = src[0 .. n) (both backend memory). */
    int (*copy)(void *be, float *dst, const float *src, size_t n);
    /** dst[0 .. n) = v. */
    int (*fill)(void *be, float *dst, float v, size_t n);

    /** y = conv3x3(x, wt) + bias (then LeakyReLU when p->leaky). y must not alias x. */
    int (*conv3x3)(void *be, const pn_rife_conv *p, float *y, const float *x, const float *wt,
                   const float *bias);
    /** y = conv_transpose4x4s2(x, wt) + bias. y must not alias x. */
    int (*convt4x4s2)(void *be, const pn_rife_convt *p, float *y, const float *x, const float *wt,
                      const float *bias);
    /** ResConv tail: y[c][i] = leaky(conv[c][i] * beta[c] + x[c][i]). y may be conv or x. */
    int (*resconv)(void *be, float *y, const float *conv, const float *x, const float *beta, int c, int hw);
    /** PixelShuffle(2): x [4c][h][w] -> y [c][2h][2w], y[k][2i+a][2j+b] = x[4k + 2a + b][i][j]. */
    int (*pixel_shuffle2)(void *be, float *y, const float *x, int c, int h, int w);
    /**
     * Bilinear resize, F.interpolate(align_corners=False) with the source coordinate
     * sx = (ox + 0.5) * (w_in / w_out) - 0.5 clamped at 0 (and the same in y), then y *= mul.
     */
    int (*resize)(void *be, float *y, const float *x, int c, int h_in, int w_in, int h_out, int w_out,
                  float mul);
    /**
     * Backward warp: y[c][i][j] = bilinear(x[c], j + flow[0][i][j], i + flow[1][i][j]) with border
     * padding (the sample point clamped to [0, w - 1] x [0, h - 1]) (grid_sample align_corners=True).
     */
    int (*warp)(void *be, float *y, const float *x, const float *flow, int c, int h, int w);
    /** out[c][i] = a[c][i] * s + b[c][i] * (1 - s), s = 1 / (1 + exp(-mask[i])). */
    int (*blend)(void *be, float *out, const float *a, const float *b, const float *mask, int c, int hw);
    /** x[i] += y[i] * k. */
    int (*axpy)(void *be, float *x, const float *y, float k, size_t n);
    /** Zero-pad: y [c][hp][wp] = x [c][h][w] at the top left, zeros elsewhere (hp >= h, wp >= w). */
    int (*pad)(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp);
    /** Crop: y [c][h][w] = the top-left h x w of x [c][hp][wp]. */
    int (*crop)(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp);
    /** Optional (NULL: the caller converts on the host). RGB8 pixels rgb [hw][3] in host memory -> dst [3][hw],
     *  each value / 255. */
    int (*from_rgb8)(void *be, float *dst, const unsigned char *rgb, size_t hw);
    /** Optional. src [3][hw] -> RGB8 pixels rgb [hw][3] in host memory: v = x * 255 + 0.5, 0 at or below 0, 255 at
     *  or above 255, else truncated (the host conversion, bit for bit). */
    int (*to_rgb8)(void *be, unsigned char *rgb, const float *src, size_t hw);
} pn_rife_ops;

/** The C reference backend (single thread, plain loops, the order every other backend is checked against). */
const pn_rife_ops *pn_rife_ops_cpu(void);

#ifdef USE_BLAS
#define PN_RIFE_HOST_THREADS 4  /* the Mac's performance cores */
/** The host backend: conv GEMMs on BLAS (Accelerate / OpenBLAS), pixel loops split over threads, resize and
 *  warp bit-exact with the C reference. */
const pn_rife_ops *pn_rife_ops_blas(void);
/** Threads for the pixel loops (1 .. 16; default PN_RIFE_HOST_THREADS). Set before running a net. */
void pn_rife_ops_blas_threads(int n);
#endif

/* ---- the network (rife.c) ---- */

/** One sized instance of the network on one backend: two image slots with their Head features. */
typedef struct pn_rife_net pn_rife_net;

/** Called after block i: flow [4][hp][wp] (img0 x, y, img1 x, y) and the mask logit [1][hp][wp], backend memory. */
typedef void (*pn_rife_stage_fn)(int block, const float *flow, const float *mask, int hp, int wp, void *user);

/**
 * Build a net for h x w frames. `tensors` are the 158 weights in pn_rife_expected() order (backend memory,
 * torch layouts). Frames are zero-padded right and bottom to a multiple of max(pad_to, pad_to / scale);
 * blocks run at pn_rife_scale_list / scale (scale 1.0, or 0.5 for big motion).
 *
 * @return  the net, or NULL with `err` set
 *
 * Thread-safe: no (one net per thread). Reentrant: yes. Signal-safe: no
 */
pn_rife_net *pn_rife_net_new(const pn_rife_ops *ops, const float *const *tensors, int h, int w, int pad_to,
                             float scale, char *err, size_t err_cap);
void pn_rife_net_free(pn_rife_net *n);
/** Padded size. */
void pn_rife_net_padded(const pn_rife_net *n, int *hp, int *wp);
/** Load slot 0 or 1 with a [3][h][w] RGB frame in [0, 1] (backend memory) and compute its Head features. */
int pn_rife_net_set_image(pn_rife_net *n, int slot, const float *rgb);
/** Slot 1 becomes slot 0 (its Head kept), so consecutive gaps sharing a keyframe compute it once. */
void pn_rife_net_shift(pn_rife_net *n);
/** The in-between at t in (0, 1) into out [3][h][w] (backend memory); `stage` may be NULL. */
int pn_rife_net_interp(pn_rife_net *n, float t, float *out, pn_rife_stage_fn stage, void *user);

#ifdef __cplusplus
}
#endif

#endif /* PN_MODELS_RIFE_H */
