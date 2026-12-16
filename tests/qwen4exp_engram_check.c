/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 engram as .ingot, the full-table proof on the K80: every row of the coded table (Ingot
 * mode 3 Q8_0 with row access) decoded on the die by the gather's own code (fc_q80r_check, the
 * routine fc_ple_gather_q80r runs) and compared byte for byte with the same row of the raw GGUF
 * table. The table splits into one shard per die as the engine splits it (whole coded blocks);
 * each shard's coded blocks are uploaded once, the raw rows in chunks. Also: the .ingot entry's
 * recorded hash of its source bytes against the hash of the raw table here.
 *
 * Lines: "SHARD s die d rows a..b: bad N first F (T s)", "CHECK rows R bad B hash_equal H",
 * "@assay metric step=0 rows=R bad_rows=B hash_equal=H".
 * Usage: qwen4exp_engram_check <engram.gguf> <engram.gguf.ingot> <dies a[,b...]>
 */
#include "../src/formats/gguf.h"
#include "cuda/fc_cuda.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/core/ingot_hash.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TABLE "per_layer_token_embd.weight"
#define CHUNK_ROWS (2u << 20)   /* raw rows per upload (272 MiB) */
#define MAX_DIES 8

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Rows [r0, r1) (whole coded blocks) checked on die dev; returns the mismatching rows. */
static uint64_t check_shard(int dev, const ingot_qrow_reader *qr, const uint8_t *image,
                            const uint8_t *raw, uint64_t r0, uint64_t r1, uint64_t row_bytes,
                            uint64_t *first) {
    uint64_t blocks = 0;
    const uint8_t *area = ingot_qrow_reader_area(qr, &blocks);
    const uint64_t rpb = ingot_qrow_reader_rows_per_block(qr);
    const uint64_t b0 = r0 / rpb, b1 = (r1 + rpb - 1) / rpb, nb = b1 - b0;
    const uint64_t lo = ingot_load_u64(area + 8 * b0), hi = ingot_load_u64(area + 8 * b1);
    fc_cuda_ctx *ctx = fc_cuda_init_device(dev);
    uint64_t *off = malloc((size_t)(nb + 1) * 8), bad_total = ~0ull;
    if (!ctx || !off || !fc_ple_q80r_available_ctx(ctx)) {
        fprintf(stderr, "engram_check: die %d: no context or no row access kernels\n", dev);
        free(off);
        return bad_total;
    }
    for (uint64_t k = 0; k <= nb; k++)
        off[k] = ingot_load_u64(area + 8 * (b0 + k)) - lo;
    fc_buffer *a = fc_buffer_alloc_ctx(ctx, (size_t)(8 * (nb + 1) + (hi - lo)));
    fc_buffer *img = fc_buffer_from_ptr_ctx(ctx, image, INGOT_Q8_ROW_IMAGE_BYTES);
    fc_buffer *chunk = fc_buffer_alloc_ctx(ctx, (size_t)(CHUNK_ROWS * row_bytes));
    unsigned long long init[2] = {0, ~0ull}, out[2] = {0, 0};
    fc_buffer *bad = fc_buffer_from_ptr_ctx(ctx, init, sizeof(init));
    if (a && img && chunk && bad) {
        fc_buffer_from_cpu_at(a, 0, off, (size_t)(8 * (nb + 1)));
        fc_buffer_from_cpu_at(a, (size_t)(8 * (nb + 1)), area + 8 * (blocks + 1) + lo,
                              (size_t)(hi - lo));
        const fc_q80r_shard s = {a, nb, img, rpb, ingot_qrow_reader_group_rows(qr)};
        int rc = 0;
        for (uint64_t r = r0; !rc && r < r1; r += CHUNK_ROWS) {
            const uint64_t n = r1 - r < CHUNK_ROWS ? r1 - r : CHUNK_ROWS;
            fc_buffer_from_cpu_at(chunk, 0, raw + r * row_bytes, (size_t)(n * row_bytes));
            rc = fc_q80r_check_ctx(ctx, &s, chunk, r - b0 * rpb, n, (int)(row_bytes / 34), bad);
            fc_sync_ctx(ctx);
        }
        fc_buffer_to_cpu_n(bad, out, sizeof(out));
        bad_total = rc ? ~0ull : out[0];
        *first = out[1] == ~0ull ? ~0ull : out[1] + b0 * rpb;
    }
    fc_buffer_free(a);
    fc_buffer_free(img);
    fc_buffer_free(chunk);
    fc_buffer_free(bad);
    fc_cuda_ctx_free(ctx);
    free(off);
    return bad_total;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <engram.gguf> <engram.gguf.ingot> <dies a[,b...]>\n", argv[0]);
        return 2;
    }
    int dies[MAX_DIES], n_dies = 0;
    for (char *t = strtok(argv[3], ","); t && n_dies < MAX_DIES; t = strtok(NULL, ","))
        dies[n_dies++] = atoi(t);
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    const pn_gguf_tensor_info *ti = g ? pn_gguf_find_tensor(g, TABLE) : NULL;
    const uint8_t *raw = g ? pn_gguf_tensor_data(g, TABLE) : NULL;
    ingot_reader *r = NULL;
    size_t at = 0;
    uint64_t size = 0;
    if (!ti || !raw || ingot_reader_open(argv[2], &r) || ingot_reader_find(r, TABLE, &at)) {
        fprintf(stderr, "engram_check: cannot open %s in %s and %s\n", TABLE, argv[1], argv[2]);
        return 1;
    }
    const ingot_entry *e = ingot_reader_entry(r, at);
    const uint8_t *payload = ingot_reader_payload(r, at, &size);
    const uint64_t rows = ti->dims[1], cols = ti->dims[0], row_bytes = cols / 32 * 34;
    const ingot_dtype q8 = (ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0);
    ingot_qrow_reader *qr = NULL;
    uint8_t *image = malloc(INGOT_Q8_ROW_IMAGE_BYTES);
    if (e->shape[0] != rows || e->shape[1] != cols || !image ||
        ingot_qrow_reader_open(q8, rows, cols, payload + 16, size - 16, &qr) ||
        ingot_q8_row_image(qr, image)) {
        fprintf(stderr, "engram_check: %s is not a %llux%llu Q8_0 row access table\n", argv[2],
                (unsigned long long)rows, (unsigned long long)cols);
        return 1;
    }
    double t0 = now_s();
    const int hash_equal = ingot_hash64(raw, (size_t)(rows * row_bytes)) == e->hash;
    printf("HASH raw table vs .ingot entry: %s (%.1f s)\n", hash_equal ? "equal" : "DIFFER",
           now_s() - t0);
    const uint64_t rpb = ingot_qrow_reader_rows_per_block(qr);
    const uint64_t blocks = (rows + rpb - 1) / rpb;
    uint64_t bad = 0;
    for (int s = 0; s < n_dies; s++) {
        uint64_t r0 = blocks * (uint64_t)s / (uint64_t)n_dies * rpb;
        uint64_t r1 = blocks * (uint64_t)(s + 1) / (uint64_t)n_dies * rpb;
        r1 = r1 < rows ? r1 : rows;
        uint64_t first = ~0ull;
        t0 = now_s();
        uint64_t b = check_shard(dies[s], qr, image, raw, r0, r1, row_bytes, &first);
        printf("SHARD %d die %d rows %llu..%llu: bad %llu first %lld (%.1f s)\n", s, dies[s],
               (unsigned long long)r0, (unsigned long long)(r1 - 1), (unsigned long long)b,
               first == ~0ull ? -1ll : (long long)first, now_s() - t0);
        fflush(stdout);
        bad += b == ~0ull ? rows : b;
    }
    printf("CHECK rows %llu bad %llu hash_equal %d\n", (unsigned long long)rows,
           (unsigned long long)bad, hash_equal);
    printf("@assay metric step=0 rows=%llu bad_rows=%llu hash_equal=%d\n",
           (unsigned long long)rows, (unsigned long long)bad, hash_equal);
    ingot_qrow_reader_close(qr);
    ingot_reader_close(r);
    pn_gguf_close(g);
    free(image);
    return bad || !hash_equal;
}
