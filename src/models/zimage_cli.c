/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_cli.c
 * @brief  `moltra image`: text-to-image from a Z-Image GGUF, with per-stage timing and an optional
 *         dump (caption features, init latent, latent mask, latent per step, image) as .npy for
 *         comparing against a reference, plus decode.png (the VAE's image before an inpaint paste-back);
 *         caption features and noise can be read from .npy instead.
 *         --dump-blocks DIR writes the first DiT forward's block outputs (zim_dit_set_tap) as DIR/NAME.npy
 *         [1][rows][cols], named as stable-diffusion.cpp's graph cuts, and stops after the last layer.
 *         --compat sdcpp rounds the DiT as stable-diffusion.cpp does (zim_dit_set_sdcpp_compat), for G1a compares only.
 *         --stop-after te writes DIR/te.npy (with --dump) and stops: the caption features only, no DiT or VAE.
 *         --step-from REF runs each step K on its own from REF/lat_{K-1}.npy (the reference's latent) to
 *         DIR/step_K.npy, then stops: G1a's per-step gate, free of the drift a full run builds up.
 *         Step latents are named by schedule index: lat_K is the latent after step K of 8, so image-to-image
 *         from start index S writes lat_{S+1}..lat_8, as the reference does.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "zimage.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef __APPLE__
#include <pthread.h>
#include <sys/qos.h>
#endif

#include "../diffusion/pn_dit_ops_cuda.h"
#include "../image/png.h"
#include "../image/rgb.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A little-endian f32 C-order .npy (version 1.0). */
static int npy_save(const char *path, const float *v, const long *shape, int ndim) {
    char dict[160], sh[96] = "";
    size_t count = 1;
    for (int i = 0; i < ndim; i++) {
        char d[24];
        snprintf(d, sizeof(d), "%ld,%s", shape[i], ndim == 1 || i < ndim - 1 ? " " : "");
        strncat(sh, d, sizeof(sh) - strlen(sh) - 1);
        count *= (size_t)shape[i];
    }
    int n = snprintf(dict, sizeof(dict), "{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }", sh);
    const int total = (10 + n + 1 + 63) / 64 * 64, hlen = total - 10;
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    unsigned char pre[10] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(hlen & 0xff),
                              (unsigned char)(hlen >> 8) };
    int ok = fwrite(pre, 1, 10, f) == 10 && fwrite(dict, 1, (size_t)n, f) == (size_t)n;
    for (int i = n; ok && i < hlen - 1; i++)
        ok = fputc(' ', f) != EOF;
    ok = ok && fputc('\n', f) != EOF && fwrite(v, sizeof(float), count, f) == count;
    return fclose(f) == 0 && ok ? 0 : -1;
}

/* Read a '<f4' C-order .npy: values (malloc'd) and the element count. */
static float *npy_load(const char *path, size_t *count) {
    FILE *f = fopen(path, "rb");
    unsigned char pre[10];
    float *v = NULL;
    char hdr[1024];
    if (!f)
        return NULL;
    if (fread(pre, 1, 10, f) == 10 && pre[0] == 0x93 && memcmp(pre + 1, "NUMPY", 5) == 0 && pre[6] == 1) {
        const size_t hlen = (size_t)pre[8] | (size_t)pre[9] << 8;
        if (hlen < sizeof(hdr) && fread(hdr, 1, hlen, f) == hlen) {
            hdr[hlen] = 0;
            const char *s = strstr(hdr, "'shape': (");
            size_t n = 1;
            if (strstr(hdr, "'<f4'") && strstr(hdr, "'fortran_order': False") && s) {
                for (s += 10; *s && *s != ')';) {
                    char *e;
                    long d = strtol(s, &e, 10);
                    if (e == s)
                        break;
                    n *= (size_t)d;
                    s = *e == ',' ? e + 1 : e;
                    while (*s == ' ')
                        s++;
                }
                v = malloc(n * sizeof(float));
                if (v && fread(v, sizeof(float), n, f) != n) {
                    free(v);
                    v = NULL;
                }
                *count = n;
            }
        }
    }
    fclose(f);
    return v;
}

typedef struct {
    const char *dir;
    int lh, lw, c, start;        /* start: the schedule index image-to-image begins at (0 for text-to-image) */
} dump_ctx;

static int dump_step(int done, int total, const float *latent, size_t n, void *user) {
    (void)total, (void)n;
    const dump_ctx *d = user;
    fprintf(stderr, "zimage: step %d/%d\n", done, total);
    if (!d->dir)
        return 0;
    char p[1200];
    const long sh[4] = { 1, d->c, d->lh, d->lw };
    snprintf(p, sizeof(p), "%s/lat_%d.npy", d->dir, d->start + done);
    return npy_save(p, latent, sh, 4) == 0 ? 0 : 1;
}

typedef struct {
    const char *dir;
    char last[48];               /* the last layer's name: written, then the forward stops */
    int n, stopped;
} blocks_ctx;

static int dump_block(void *user, const char *name, const float *v, int rows, int cols) {
    blocks_ctx *b = user;
    char p[1200];
    const long sh[3] = { 1, rows, cols };
    snprintf(p, sizeof(p), "%s/%s.npy", b->dir, name);
    if (npy_save(p, v, sh, 3) != 0)
        return 1;
    b->n++;
    b->stopped = strcmp(name, b->last) == 0;
    return b->stopped;
}

static int write_png(const char *path, const uint8_t *rgb, int w, int h) {
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f = pn_png_encode(rgb, w, h, &png, &n) == 0 ? fopen(path, "wb") : NULL;
    int ok = f && fwrite(png, 1, n, f) == n;
    if (f)
        ok = fclose(f) == 0 && ok;
    free(png);
    return ok ? 0 : -1;
}

/*
 * A PNG at w x h, resized when it is not (Pillow Lanczos, as diffusers' VaeImageProcessor does); *w = 0 on
 * entry takes the file's own size floored to a multiple of 16 (diffusers' default). With `mask`: the luma
 * (alpha 0 reads as white = repaint) resized as one channel, then binarised at 0.5 as diffusers' mask
 * processor does, w * h bytes of 0 / 1; else packed RGB. NULL on failure.
 */
static uint8_t *load_png(const char *path, int *w, int *h, int mask) {
    FILE *f = fopen(path, "rb");
    unsigned char *bytes = NULL;
    long n = -1;
    if (f && fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (bytes = malloc((size_t)n)) && fread(bytes, 1, (size_t)n, f) != (size_t)n)
        n = -1;
    if (f)
        fclose(f);
    uint8_t *rgb = NULL, *alpha = NULL, *src = NULL, *out = NULL;
    int pw = 0, ph = 0;
    if (!(n > 0 && bytes && pn_png_decode(bytes, (size_t)n, &rgb, &pw, &ph, mask ? &alpha : NULL) == 0)) {
        fprintf(stderr, "zimage: cannot read %s as PNG\n", path);
        free(bytes);
        return NULL;
    }
    free(bytes);
    if (*w == 0)
        *w = pw - pw % 16, *h = ph - ph % 16;
    const int ch = mask ? 1 : 3;
    const size_t np = (size_t)pw * ph;
    if (*w < 16 || *h < 16)
        fprintf(stderr, "zimage: %s is %dx%d, smaller than 16x16\n", path, pw, ph);
    else if ((out = malloc((size_t)*w * *h * ch)) && mask && (src = malloc(np))) {
        pn_rgb_to_luma(rgb, pw, ph, src);
        for (size_t i = 0; alpha && i < np; i++)
            src[i] = alpha[i] == 0 ? 255 : src[i];
    }
    if (out && ((mask && !src) || pn_u8_resize_lanczos(mask ? src : rgb, pw, ph, ch, out, *w, *h) != 0))
        free(out), out = NULL;
    for (size_t i = 0; out && mask && i < (size_t)*w * *h; i++)
        out[i] = out[i] >= 128;
    if (out && (pw != *w || ph != *h))
        fprintf(stderr, "zimage: %s %dx%d resized to %dx%d\n", path, pw, ph, *w, *h);
    free(rgb), free(alpha), free(src);
    return out;
}

static void usage(void) {
    fprintf(stderr, "usage: moltra image --model Z.gguf --prompt TEXT [--size WxH] [--seed N] [-o out.png]\n"
                    "                    [--profile oracle|q8] [--te f32|q8] [--threads N] [--dump DIR] [--cap te.npy] [--noise noise.npy]\n"
                    "                    [--dump-blocks DIR] [--compat exact|sdcpp] [--stop-after te] [--step-from REF_DIR]\n"
                    "                    [--backend cpu|cuda] [--device N]\n"
                    "                    [--init base.png [--strength S] [--mask repaint.png]]\n"
                    "  --init / --mask are resized to --size (Lanczos); without --size, the init image's size floored to 16\n"
                    "  --backend cuda: the DiT and VAE on one CUDA die (the q8 profile); the text encoder stays on the CPU\n"
                    "  --dump-blocks: the first DiT forward's block outputs as .npy, then stop (per-block compares)\n"
                    "  --compat sdcpp: round as stable-diffusion.cpp does (G1a compares against its references only)\n"
                    "  --stop-after te: write the --dump DIR te.npy, then stop (no DiT or VAE)\n"
                    "  --step-from REF_DIR: each step K on its own from REF_DIR/lat_{K-1}.npy, to the --dump DIR\n"
                    "                       step_K.npy (K = 1..8), then stop (no VAE): G1a's per-step gate\n");
}

int pn_zimage_cli_main(int argc, char **argv) {
    const char *model = NULL, *prompt = NULL, *out = "out.png", *dump = NULL, *cap_in = NULL, *noise_in = NULL, *blocks = NULL;
    const char *init_in = NULL, *mask_in = NULL, *step_from = NULL;
    int q8 = 0, cuda = 0, device = 0, sdcpp = 0, te_only = 0;
    double strength = -1.0;
    int w = 512, h = 512, threads = 0, size_set = 0;
    unsigned long long seed = 42;
    zim_te_format tef = ZIM_TE_F32;
    for (int i = 1; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        int used = 1;
        if (strcmp(a, "--model") == 0 && v) model = v;
        else if (strcmp(a, "--prompt") == 0 && v) prompt = v;
        else if (strcmp(a, "--size") == 0 && v && sscanf(v, "%dx%d", &w, &h) == 2) size_set = 1;
        else if (strcmp(a, "--seed") == 0 && v) seed = strtoull(v, NULL, 10);
        else if (strcmp(a, "-o") == 0 && v) out = v;
        else if (strcmp(a, "--te") == 0 && v && (strcmp(v, "f32") == 0 || strcmp(v, "q8") == 0))
            tef = strcmp(v, "q8") == 0 ? ZIM_TE_Q8_0 : ZIM_TE_F32;
        else if (strcmp(a, "--threads") == 0 && v) threads = atoi(v);
        else if (strcmp(a, "--profile") == 0 && v && (strcmp(v, "oracle") == 0 || strcmp(v, "q8") == 0))
            q8 = strcmp(v, "q8") == 0;
        else if (strcmp(a, "--dump") == 0 && v) dump = v;
        else if (strcmp(a, "--dump-blocks") == 0 && v) blocks = v;
        else if (strcmp(a, "--cap") == 0 && v) cap_in = v;
        else if (strcmp(a, "--noise") == 0 && v) noise_in = v;
        else if (strcmp(a, "--init") == 0 && v) init_in = v;
        else if (strcmp(a, "--mask") == 0 && v) mask_in = v;
        else if (strcmp(a, "--strength") == 0 && v) strength = strtod(v, NULL);
        else if (strcmp(a, "--backend") == 0 && v && (strcmp(v, "cpu") == 0 || strcmp(v, "cuda") == 0))
            cuda = strcmp(v, "cuda") == 0;
        else if (strcmp(a, "--device") == 0 && v) device = atoi(v);
        else if (strcmp(a, "--compat") == 0 && v && (strcmp(v, "exact") == 0 || strcmp(v, "sdcpp") == 0))
            sdcpp = strcmp(v, "sdcpp") == 0;
        else if (strcmp(a, "--stop-after") == 0 && v && strcmp(v, "te") == 0) te_only = 1;
        else if (strcmp(a, "--step-from") == 0 && v) step_from = v;
        else used = 0;
        if (!used) {
            usage();
            return 2;
        }
    }
    if (!model || (!prompt && !cap_in) || w < 16 || h < 16 || w % 16 || h % 16 || (mask_in && !init_in) ||
        (te_only && !dump) || (step_from && (!dump || init_in || blocks)) ||
        (strength != -1.0 && !(strength > 0.0 && strength <= 1.0))) {
        usage();
        return 2;
    }
    /* image-to-image / inpaint inputs first: the init image may set the size */
    uint8_t *init_rgb = NULL, *mask_full = NULL;
    if (init_in) {
        if (!size_set)
            w = h = 0;
        if (!(init_rgb = load_png(init_in, &w, &h, 0)))
            return 1;
        if (mask_in && !(mask_full = load_png(mask_in, &w, &h, 1))) {
            free(init_rgb);
            return 1;
        }
    }
    if (dump)
        mkdir(dump, 0755);
    if (blocks)
        mkdir(blocks, 0755);
    double t0 = now_s();
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);   /* threads started from here inherit it */
#endif
    zim_model *m = NULL;
    if (cuda) {   /* the DiT (Q8_0) and the VAE (f32) on one die, nothing of either kept on the host; the text
                   * encoder (Q8_0) joins them for the prompt (PN_ZIMAGE_TE=cpu: on the CPU) */
        char why[256] = "";
        const pn_dit_ops *ops = pn_dit_ops_cuda(device, why, sizeof(why));
        if (!ops)
            fprintf(stderr, "zimage: no CUDA backend: %s\n", why);
        else if (!q8)
            fprintf(stderr, "zimage: --backend cuda runs the q8 profile (the oracle's DiT does not fit a die)\n");
        else
            m = zim_open_ops(model, 1, ZIM_TE_Q8_0, ops, zim_vae_ops_cuda());
        if (!m && pn_dit_cuda_take_error(why, sizeof(why)))
            fprintf(stderr, "zimage: cuda: %s\n", why);
    } else {
        m = q8 ? zim_open_q8(model) : zim_open(model, tef);
    }
    if (!m) {
        free(init_rgb), free(mask_full);
        return 1;
    }
    zim_dit_set_sdcpp_compat(m, sdcpp);
    pn_dit_ops_cpu(threads);
    fprintf(stderr, "zimage: loaded in %.1f s\n", now_s() - t0);
    if (cuda) {
        size_t fr = 0, tot = 0;
        pn_dit_cuda_mem(&fr, &tot);
        fprintf(stderr, "zimage: cuda device %d: %.0f MiB held, %.0f of %.0f MiB free\n", device,
                (double)pn_dit_cuda_bytes(NULL) / 1048576.0, (double)fr / 1048576.0, (double)tot / 1048576.0);
        pn_dit_cuda_decode_stats ds;
        pn_dit_cuda_decode_stats_get(&ds);
        if (ds.die_tensors || ds.cpu_tensors)
            fprintf(stderr, "zimage: coded tensors: %llu decoded on the die (%.2f GB, %.1f s), %llu on the CPU\n",
                    ds.die_tensors, (double)ds.die_bytes / 1e9, ds.die_s, ds.cpu_tensors);
        if (ds.match_tensors)
            fprintf(stderr, "zimage: match tensors on the die: %llu (%.2f GB) in %llu walks, %.1f s "
                            "(kernel %.1f s), partner pool peak %.2f GiB, lane peak %.2f GiB\n",
                    ds.match_tensors, (double)ds.match_bytes / 1e9, ds.match_walks, ds.match_s,
                    ds.match_kernel_s, (double)ds.match_pool_peak / 1073741824.0,
                    (double)ds.match_held_peak / 1073741824.0);
    }
    float *cap = NULL, *noise = NULL, *lat = NULL;
    uint8_t *rgb = NULL;
    float *init_lat = NULL, *mask_lat = NULL;
    double enc_s = 0;
    int n_cap = 0, rc = 1;
    char p[1200];
    t0 = now_s();
    if (cap_in) {
        size_t cnt = 0;
        cap = npy_load(cap_in, &cnt);
        n_cap = cap && cnt % (size_t)m->cap_dim == 0 ? (int)(cnt / (size_t)m->cap_dim) : 0;
    } else if (zim_te_encode(m, prompt, &cap, &n_cap) == 0) {
        zim_te_unload(m);
    }
    const double te_s = now_s() - t0;
    const int lh = h / 8, lw = w / 8;
    const size_t ln = (size_t)m->in_ch * lh * lw;
    if (n_cap < 1) {
        fprintf(stderr, "zimage: no caption features\n");
        goto done;
    }
    if (noise_in) {
        size_t cnt = 0;
        if (!(noise = npy_load(noise_in, &cnt)) || cnt != ln) {
            fprintf(stderr, "zimage: %s is not a %zu-value latent\n", noise_in, ln);
            goto done;
        }
    }
    if (dump) {
        const long sh[3] = { 1, n_cap, m->cap_dim };
        snprintf(p, sizeof(p), "%s/te.npy", dump);
        if (npy_save(p, cap, sh, 3) != 0)
            goto done;
    }
    if (te_only) {
        fprintf(stderr, "zimage: %s  te %.1f s\n", p, te_s);
        rc = 0;
        goto done;
    }
    if (step_from) {   /* step K+1 from the reference's lat_K, each on its own */
        zim_sample_req sreq = { .cap = cap, .n_cap = n_cap, .width = w, .height = h };
        const long sh[4] = { 1, m->in_ch, lh, lw };
        if (!(lat = malloc(ln * sizeof(float))))
            goto done;
        for (int k = 0; k < m->steps; k++) {
            size_t cnt = 0;
            snprintf(p, sizeof(p), "%s/lat_%d.npy", step_from, k);
            float *x = npy_load(p, &cnt);
            int ok = x && cnt == ln;
            if (!ok)
                fprintf(stderr, "zimage: %s is not a %zu-value latent\n", p, ln);
            t0 = now_s();
            ok = ok && zim_sample_step(m, &sreq, k, x, lat) == 0;
            free(x);
            snprintf(p, sizeof(p), "%s/step_%d.npy", dump, k + 1);
            if (!ok || npy_save(p, lat, sh, 4) != 0)
                goto done;
            fprintf(stderr, "zimage: %s  %.1f s\n", p, now_s() - t0);
        }
        rc = 0;
        goto done;
    }
    /* image-to-image / inpaint: the init image encoded, the mask (white or alpha 0 = repaint) at latent size */
    if (init_in) {
        float *planar = malloc((size_t)3 * w * h * sizeof(float));
        init_lat = malloc(ln * sizeof(float));
        t0 = now_s();
        int ok = planar && init_lat;
        if (ok)
            pn_rgb_to_planar(init_rgb, w, h, planar);
        ok = ok && zim_vae_encode(m, planar, h, w, init_lat) == 0;
        enc_s = now_s() - t0;
        free(planar);
        if (!ok) {
            fprintf(stderr, "zimage: cannot encode %s (the model needs its VAE encoder)\n", init_in);
            goto done;
        }
    }
    if (mask_full) {
        if (!(mask_lat = malloc((size_t)lh * lw * sizeof(float))))
            goto done;
        zim_mask_to_latent(mask_full, w, h, mask_lat);
    }
    lat = malloc(ln * sizeof(float));
    rgb = malloc((size_t)3 * w * h);
    zim_sample_req req = { .cap = cap, .n_cap = n_cap, .width = w, .height = h, .seed = (uint64_t)seed, .noise = noise,
                           .on_step = dump_step };
    req.init = init_lat, req.mask = mask_lat;
    req.strength = strength > 0.0 ? strength : mask_lat ? 1.0 : 0.6;
    dump_ctx dc = { dump, lh, lw, m->in_ch, init_lat ? zim_img2img_start(m, req.strength) : 0 };
    req.user = &dc;
    if (dump && init_lat) {
        const long sh[4] = { 1, m->in_ch, lh, lw }, shm[4] = { 1, 1, lh, lw };
        snprintf(p, sizeof(p), "%s/init_lat.npy", dump);
        int ok = npy_save(p, init_lat, sh, 4) == 0;
        snprintf(p, sizeof(p), "%s/mask_lat.npy", dump);
        if (!ok || (mask_lat && npy_save(p, mask_lat, shm, 4) != 0))
            goto done;
    }
    blocks_ctx bc = { blocks, "", 0, 0 };
    if (blocks) {
        snprintf(bc.last, sizeof(bc.last), "layers.%d.txt_img", m->n_layers - 1);
        zim_dit_set_tap(m, dump_block, &bc);
    }
    t0 = now_s();
    if (!lat || !rgb || zim_sample(m, &req, lat, NULL) != 0) {
        if (bc.stopped) {
            fprintf(stderr, "zimage: %d block dumps written to %s\n", bc.n, blocks);
            rc = 0;
        }
        goto done;
    }
    const double dit_s = now_s() - t0;
    float *img = malloc((size_t)3 * w * h * sizeof(float));
    t0 = now_s();
    int dec = img ? zim_vae_decode(m, lat, lh, lw, img) : -1;
    const double vae_s = now_s() - t0;
    if (dec == 0) {
        pn_rgb_from_planar(img, w, h, rgb);
        if (dump) {   /* the VAE's image, before an inpaint paste-back */
            snprintf(p, sizeof(p), "%s/decode.png", dump);
            dec = write_png(p, rgb, w, h);
        }
        if (dec == 0 && mask_full)
            zim_inpaint_paste(rgb, init_rgb, mask_full, w, h, 8);
        if (dump) {
            const long sh[4] = { 1, 3, h, w };
            snprintf(p, sizeof(p), "%s/image.npy", dump);
            dec = npy_save(p, img, sh, 4);
        }
    }
    free(img);
    if (dec == 0 && write_png(out, rgb, w, h) == 0) {
        fprintf(stderr, "zimage: %s  te %.1f s  enc %.1f s  dit %.1f s  vae %.1f s\n", out, te_s, enc_s, dit_s, vae_s);
        rc = 0;
    }
done:
    if (cuda) {
        char why[256];
        size_t peak = 0;
        pn_dit_cuda_bytes(&peak);
        if (pn_dit_cuda_take_error(why, sizeof(why)))
            fprintf(stderr, "zimage: cuda: %s\n", why), rc = 1;
        fprintf(stderr, "zimage: cuda peak %.0f MiB\n", (double)peak / 1048576.0);
    }
    free(cap), free(noise), free(lat), free(rgb), free(init_lat), free(mask_lat), free(init_rgb), free(mask_full);
    zim_close(m);
    return rc;
}
