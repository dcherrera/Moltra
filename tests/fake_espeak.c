/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fake_espeak.c
 * @brief  Test stand-in for libespeak-ng (built as a shared object, loaded by the G2P through
 *         PN_ESPEAK_LIB): the three entry points the G2P calls; every word reads as espeak's
 *         IPA for "Kokoro" with tie bars, so the test sees the symbol mapping.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stddef.h>

int espeak_Initialize(int output, int buflength, const char *path, int options)
{
    (void)output, (void)buflength, (void)path, (void)options;
    return 22050;
}

int espeak_SetVoiceByName(const char *name)
{
    (void)name;
    return 0;
}

const char *espeak_TextToPhonemes(const void **textptr, int textmode, int phonememode)
{
    (void)textmode, (void)phonememode;
    *textptr = NULL;
    return "k\xCB\x88o^\xCA\x8Ak\xC9\x99\xC9\xB9o^\xCA\x8A";
}
