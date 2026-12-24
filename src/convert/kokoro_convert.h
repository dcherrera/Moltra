/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_convert.h
 * @brief  Kokoro-82M converter: HF directory (config.json, kokoro-v1_0.pth, voices/) + misaki
 *         lexicon directory -> one GGUF (arch "kokoro"). See kokoro_convert.c for the layout.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_CONVERT_KOKORO_CONVERT_H
#define PN_CONVERT_KOKORO_CONVERT_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int tensors;              /* written, voices included */
    int voices;
    uint64_t params;          /* model values (voices excluded) */
    uint64_t lexicon_entries; /* all four lexicons, after grow_dictionary */
    uint64_t lexicon_grown;   /* entries grow_dictionary added */
    uint64_t heteronyms;      /* POS-table entries in the source lexicons */
} kokoro_convert_report;

/** Returns 0, or -1 with a reason in err. revision is recorded as general.source.revision. */
int pn_kokoro_convert(const char *hf_dir, const char *misaki_dir, const char *out_path,
                      const char *revision, kokoro_convert_report *rep, char *err, size_t cap);

#endif /* PN_CONVERT_KOKORO_CONVERT_H */
