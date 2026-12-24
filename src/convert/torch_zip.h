/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   torch_zip.h
 * @brief  Reader for PyTorch .pt / .pth files (the zip format torch.save writes): the zip
 *         directory plus a whitelisted pickle subset that never executes anything. Only these
 *         globals are accepted: torch._utils._rebuild_tensor_v2 / _rebuild_parameter,
 *         collections.OrderedDict and the torch *Storage types; any other global (os.system,
 *         builtins.eval, ...) refuses the file with its name in the error.
 *
 * Nested dicts are flattened with "." ("predictor.lstm.weight_ih_l0"). Tensor data point into
 * the memory-mapped file (zero copy); non-tensor leaves (ints, floats, None, strings) are kept
 * as scalars so callers can read small config values. Legacy (pre-zip) files are refused.
 *
 * @status None
 * @issues - ZIP64 archives (> 4 GiB) are refused.
 * @todo   None
 */
#ifndef PN_CONVERT_TORCH_ZIP_H
#define PN_CONVERT_TORCH_ZIP_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    PN_TZ_F32 = 0,
    PN_TZ_F16,
    PN_TZ_BF16,
    PN_TZ_F64,
    PN_TZ_I64,
    PN_TZ_I32,
    PN_TZ_I16,
    PN_TZ_I8,
    PN_TZ_U8,
    PN_TZ_BOOL
} pn_tz_dtype;

#define PN_TZ_MAX_DIMS 8

typedef struct {
    char name[256];
    pn_tz_dtype dtype;
    int ndim;
    int64_t shape[PN_TZ_MAX_DIMS];
    int64_t stride[PN_TZ_MAX_DIMS];  /* in elements */
    int contiguous;                  /* row-major with no gaps */
    const void *data;                /* first element (storage + offset) */
    size_t nbytes;                   /* numel * element size */
    int64_t numel;
} pn_tz_tensor;

typedef enum { PN_TZ_SCALAR_NONE = 0, PN_TZ_SCALAR_INT, PN_TZ_SCALAR_FLOAT, PN_TZ_SCALAR_BOOL,
               PN_TZ_SCALAR_STR } pn_tz_scalar_kind;

typedef struct {
    char name[256];
    pn_tz_scalar_kind kind;
    int64_t i;
    double f;
    char s[128];
} pn_tz_scalar;

typedef struct pn_tz_file pn_tz_file;

/** Open and parse; NULL with a plain reason in err on any failure or refused content. */
pn_tz_file *pn_tz_open(const char *path, char *err, size_t err_cap);
/** Same, over a buffer the caller keeps alive (tests, in-memory voice packs). */
pn_tz_file *pn_tz_open_mem(const void *data, size_t len, char *err, size_t err_cap);
void pn_tz_close(pn_tz_file *f);

size_t pn_tz_tensor_count(const pn_tz_file *f);
const pn_tz_tensor *pn_tz_tensor_at(const pn_tz_file *f, size_t i);
const pn_tz_tensor *pn_tz_find(const pn_tz_file *f, const char *name);
size_t pn_tz_scalar_count(const pn_tz_file *f);
const pn_tz_scalar *pn_tz_scalar_at(const pn_tz_file *f, size_t i);

size_t pn_tz_dtype_size(pn_tz_dtype t);
const char *pn_tz_dtype_name(pn_tz_dtype t);

#endif /* PN_CONVERT_TORCH_ZIP_H */
