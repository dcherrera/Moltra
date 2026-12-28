/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_load.c
 * @brief  pn_rife_bind (rife_load.h): metadata and tensor-table checks, then the pointers.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "rife_load.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail(char *err, size_t cap, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (err && cap)
        vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static int arr_is(pn_gguf_file *f, const char *key, const int *want)
{
    pn_gguf_arr *a = pn_gguf_get_arr(f, key);
    if (!a || a->n != PN_RIFE_BLOCKS || a->elem_type != GGUF_TYPE_INT32)
        return 0;
    for (int i = 0; i < PN_RIFE_BLOCKS; i++) {
        int32_t v;
        memcpy(&v, (const char *)a->data + 4 * i, 4);  /* the array may sit unaligned in the map */
        if (v != want[i])
            return 0;
    }
    return 1;
}

int pn_rife_bind(pn_gguf_file *f, pn_rife_weights *w, char *err, size_t err_cap)
{
    if (!f || !w)
        return fail(err, err_cap, "rife: no file");
    const char *arch = pn_gguf_get_str(f, "general.architecture"), *ver = pn_gguf_get_str(f, "rife.version");
    if (!arch || strcmp(arch, "rife") != 0)
        return fail(err, err_cap, "rife: architecture is %s, not rife", arch ? arch : "(none)");
    if (!ver || strcmp(ver, "4.25") != 0)
        return fail(err, err_cap, "rife: version %s, this build runs 4.25", ver ? ver : "(none)");
    if (!arr_is(f, "rife.scale_list", pn_rife_scale_list) || !arr_is(f, "rife.block_channels", pn_rife_block_channels))
        return fail(err, err_cap, "rife: scale_list / block_channels differ from RIFE 4.25");
    uint32_t pad = pn_gguf_get_u32(f, "rife.pad_to", 0);
    if (pad == 0 || pad % PN_RIFE_PAD_TO != 0)
        return fail(err, err_cap, "rife: rife.pad_to %u is not a multiple of %d", pad, PN_RIFE_PAD_TO);
    if (f->n_tensors != PN_RIFE_TENSORS)
        return fail(err, err_cap, "rife: %llu tensors, want %d", (unsigned long long)f->n_tensors, PN_RIFE_TENSORS);
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        const pn_gguf_tensor_info *ti = &f->tensors[i];
        const pn_rife_tensor_spec *s = &spec[i];
        if (ti->name.len != strlen(s->name) || memcmp(ti->name.data, s->name, ti->name.len) != 0)
            return fail(err, err_cap, "rife: tensor %d is %.*s, want %s", i, (int)ti->name.len, ti->name.data, s->name);
        if (ti->type != GGUF_QUANT_F32)
            return fail(err, err_cap, "rife: %s is not f32", s->name);
        int ok = ti->n_dims == (uint32_t)s->ndim;
        for (int d = 0; ok && d < s->ndim; d++)
            ok = ti->dims[d] == (uint64_t)s->shape[s->ndim - 1 - d];
        if (!ok)
            return fail(err, err_cap, "rife: %s has the wrong shape", s->name);
        uint64_t end = ti->offset + (uint64_t)pn_rife_numel(s) * sizeof(float);
        if (end > f->data_size || ti->offset % sizeof(float) != 0)
            return fail(err, err_cap, "rife: %s lies outside the data section", s->name);
        w->t[i] = (const float *)((const char *)f->data + ti->offset);
    }
    w->pad_to = (int)pad;
    return 0;
}
