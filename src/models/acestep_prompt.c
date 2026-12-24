/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_prompt.c
 * @brief  Implementation of the ACE-Step caption and lyric prompts.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_prompt.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *or_na(const char *s) { return s && s[0] ? s : "N/A"; }

static int is_instrumental(const char *lyrics)
{
    return !lyrics || !lyrics[0] || strcmp(lyrics, PN_ACE_INSTRUMENTAL) == 0;
}

/* printf into a malloc'd string of the exact size, or NULL. */
static char *format_alloc(const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (s)
        vsnprintf(s, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    return s;
}

char *pn_ace_caption_prompt(const pn_ace_prompt_in *in)
{
    char bpm[16] = "N/A";
    if (!in || !in->caption)
        return NULL;
    if (in->bpm > 0)
        snprintf(bpm, sizeof(bpm), "%d", in->bpm);
    return format_alloc("# Instruction\n%s\n\n# Caption\n%s\n\n# Metas\n- bpm: %s\n- timesignature: %s\n"
                        "- keyscale: %s\n- duration: %d seconds\n<|endoftext|>\n",
                        in->instruction  ? in->instruction
                        : in->from_codes ? PN_ACE_INSTR_FROM_CODES
                                         : PN_ACE_INSTR_TEXT2MUSIC,
                        in->caption, bpm,
                        or_na(in->time_sig), or_na(in->key), (int)in->duration_s);
}

char *pn_ace_lyric_prompt(const pn_ace_prompt_in *in)
{
    if (!in)
        return NULL;
    int inst = is_instrumental(in->lyrics);
    const char *lang = inst || !in->language || !in->language[0] ? "unknown" : in->language;
    return format_alloc("# Languages\n%s\n\n# Lyric\n%s<|endoftext|>", lang, inst ? PN_ACE_INSTRUMENTAL : in->lyrics);
}
