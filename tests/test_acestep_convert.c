/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_convert.c
 * @brief  The ACE-Step converter on a tiny synthetic checkpoint the test writes under build/: the DiT file
 *         (HF names, BF16 bytes, reversed dims, the silence latent transposed to time-major, hparams), the
 *         VAE (weight norm folded to F32 exactly as g * v / ||v||, no g / v left, the rest BF16), the two
 *         Qwen3 files (llama.cpp names, tied head, tokenizer), provenance, and the refusals (missing silence
 *         latent, untied head, non-BF16 tensor, unmapped name).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "safetensors/safetensors.h"

#include "../src/convert/acestep_convert.h"
#include "../src/formats/gguf.h"

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

#define ROOT "build/test_acestep_convert"
#define HF ROOT "/hf"
#define OUT ROOT "/out"
#define SIL_N (64 * 15000)

static void put(const char *rel, const char *text)
{
    char path[512];
    snprintf(path, sizeof(path), HF "/%s", rel);
    FILE *f = fopen(path, "wb");
    fputs(text, f);
    fclose(f);
}

static uint16_t bf16(float v)
{
    uint32_t u;
    memcpy(&u, &v, 4);
    return (uint16_t)(u >> 16);
}

static float f32_of(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Write `<HF>/<rel>` with `n` tensors, tensor i filled with 0.5 + 0.25 * k - i as BF16; F32 when f32[i] == 1,
   labelled F16 (same bits) when 2. */
static void write_st(const char *rel, const char *const *names, const int64_t (*shapes)[3], const int *nd,
                     const int *f32, int n)
{
    char path[512];
    fs_writer *w = fs_writer_new();
    void *bufs[8];
    snprintf(path, sizeof(path), HF "/%s", rel);
    for (int i = 0; i < n; i++) {
        size_t elems = 1;
        for (int d = 0; d < nd[i]; d++)
            elems *= (size_t)shapes[i][d];
        bufs[i] = calloc(elems, 4);
        for (size_t k = 0; k < elems; k++) {
            float v = 0.5f + 0.25f * (float)(k % 9) - (float)i;
            if (f32 && f32[i] == 1)
                ((float *)bufs[i])[k] = v;
            else
                ((uint16_t *)bufs[i])[k] = bf16(v);
        }
        fs_dtype dt = !f32 || !f32[i] ? FS_DTYPE_BF16 : (f32[i] == 1 ? FS_DTYPE_F32 : FS_DTYPE_F16);
        fs_writer_add_tensor(w, names[i], dt, shapes[i], nd[i], bufs[i]);
    }
    CHECK(fs_writer_save(w, path), "save %s", path);
    for (int i = 0; i < n; i++)
        free(bufs[i]);
    fs_writer_free(w);
}

/* torch.save of one contiguous f32 [1, 64, 15000] tensor: data.pkl (protocol 2) + data/0, stored zip. */
static const unsigned char silence_pkl[] = {
    0x80, 0x02, 'c', 't', 'o', 'r', 'c', 'h', '.', '_', 'u', 't', 'i', 'l', 's', '\n', '_', 'r', 'e', 'b', 'u',
    'i', 'l', 'd', '_', 't', 'e', 'n', 's', 'o', 'r', '_', 'v', '2', '\n', 'q', 0x00, '(', '(', 'X', 0x07, 0, 0,
    0, 's', 't', 'o', 'r', 'a', 'g', 'e', 'q', 0x01, 'c', 't', 'o', 'r', 'c', 'h', '\n', 'F', 'l', 'o', 'a', 't',
    'S', 't', 'o', 'r', 'a', 'g', 'e', '\n', 'q', 0x02, 'X', 0x01, 0, 0, 0, '0', 'q', 0x03, 'X', 0x03, 0, 0, 0,
    'c', 'p', 'u', 'q', 0x04, 'J', 0x00, 0xa6, 0x0e, 0x00, 't', 'q', 0x05, 'Q', 'K', 0x00, 'K', 0x01, 'K', 0x40,
    'M', 0x98, 0x3a, 0x87, 'q', 0x06, 'J', 0x00, 0xa6, 0x0e, 0x00, 'M', 0x98, 0x3a, 'K', 0x01, 0x87, 'q', 0x07,
    0x89, 'c', 'c', 'o', 'l', 'l', 'e', 'c', 't', 'i', 'o', 'n', 's', '\n', 'O', 'r', 'd', 'e', 'r', 'e', 'd',
    'D', 'i', 'c', 't', '\n', 'q', 0x08, ')', 'R', 'q', 0x09, 't', 'q', 0x0a, 'R', 'q', 0x0b, '.'};

static void le16(FILE *f, uint32_t v) { fputc((int)(v & 0xff), f); fputc((int)((v >> 8) & 0xff), f); }
static void le32(FILE *f, uint32_t v) { le16(f, v & 0xffff); le16(f, v >> 16); }

static void zip_local(FILE *f, const char *name, const void *data, uint32_t len)
{
    le32(f, 0x04034b50u);
    for (int i = 0; i < 7; i++)
        le16(f, 0);
    le32(f, len);
    le32(f, len);
    le16(f, (uint32_t)strlen(name));
    le16(f, 0);
    fwrite(name, 1, strlen(name), f);
    fwrite(data, 1, len, f);
}

static void zip_central(FILE *f, const char *name, uint32_t len, uint32_t off)
{
    le32(f, 0x02014b50u);
    for (int i = 0; i < 8; i++)
        le16(f, 0);
    le32(f, len);
    le32(f, len);
    le16(f, (uint32_t)strlen(name));
    for (int i = 0; i < 4; i++)
        le16(f, 0);
    le32(f, 0);
    le32(f, off);
    fwrite(name, 1, strlen(name), f);
}

static void write_silence(const float *v)
{
    const char *n1 = "silence_latent/data.pkl", *n2 = "silence_latent/data/0";
    FILE *f = fopen(HF "/acestep-v15-turbo/silence_latent.pt", "wb");
    zip_local(f, n1, silence_pkl, sizeof(silence_pkl));
    uint32_t off2 = (uint32_t)ftell(f);
    zip_local(f, n2, v, SIL_N * 4);
    uint32_t cd = (uint32_t)ftell(f);
    zip_central(f, n1, sizeof(silence_pkl), 0);
    zip_central(f, n2, SIL_N * 4, off2);
    uint32_t cd_len = (uint32_t)ftell(f) - cd;
    le32(f, 0x06054b50u);
    le16(f, 0);
    le16(f, 0);
    le16(f, 2);
    le16(f, 2);
    le32(f, cd_len);
    le32(f, cd);
    le16(f, 0);
    fclose(f);
}

#include "acestep_convert_fixtures.inc"
#include "acestep_convert_checks.inc"

int main(void)
{
    mkdir("build", 0755);
    mkdir(ROOT, 0755);
    mkdir(HF, 0755);
    mkdir(OUT, 0755);
    write_fixtures();
    test_full_conversion();
    test_refusals();
    if (failures) {
        printf("test_acestep_convert: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_convert: all passed\n");
    return 0;
}
