/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_fallback.c
 * @brief  Out-of-vocabulary words: espeak-ng when its library can be loaded at run time
 *         (dlopen of a system libespeak-ng; never linked or vendored; PN_ESPEAK_LIB names a
 *         specific file), its IPA mapped to misaki's symbols as misaki's EspeakFallback does;
 *         otherwise the NRL letter-to-sound rules (g2p_nrl.c) read it; spelling letter by letter
 *         from the gold lexicon is the last resort (and the only one in PN_G2P_FALLBACK_SPELL).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "g2p_internal.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

typedef int (*espeak_init_fn)(int output, int buflength, const char *path, int options);
typedef int (*espeak_voice_fn)(const char *name);
typedef const char *(*espeak_phonemes_fn)(const void **textptr, int textmode, int phonememode);

#define ESPEAK_RETRIEVAL 1
#define ESPEAK_CHARS_UTF8 1
#define ESPEAK_IPA_TIE (0x02 | 0x80 | ('^' << 8))

typedef struct {
    void *lib;
    espeak_phonemes_fn to_phonemes;
} g2p_espeak;

int g2p_espeak_open(pn_g2p *g)
{
    static const char *names[] = { "libespeak-ng.dylib", "/opt/homebrew/lib/libespeak-ng.dylib",
                                   "/usr/local/lib/libespeak-ng.dylib", "libespeak-ng.so.1", "libespeak-ng.so" };
    const char *forced = getenv("PN_ESPEAK_LIB");
    g2p_espeak *e;
    void *lib = NULL;
    espeak_init_fn init;
    espeak_voice_fn voice;

    if (forced && *forced)
        lib = dlopen(forced, RTLD_NOW | RTLD_LOCAL);
    for (size_t i = 0; !lib && !forced && i < sizeof(names) / sizeof(names[0]); i++)
        lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        return -1;
    init = (espeak_init_fn)dlsym(lib, "espeak_Initialize");
    voice = (espeak_voice_fn)dlsym(lib, "espeak_SetVoiceByName");
    e = calloc(1, sizeof(*e));
    if (!e || !init || !voice || !(e->to_phonemes = (espeak_phonemes_fn)dlsym(lib, "espeak_TextToPhonemes")) ||
        init(ESPEAK_RETRIEVAL, 0, NULL, 0) < 0 || voice(g->british ? "en-gb" : "en-us") != 0) {
        free(e);
        dlclose(lib);
        return -1;
    }
    e->lib = lib;
    g->espeak = e;
    return 0;
}

void g2p_espeak_close(pn_g2p *g)
{
    g2p_espeak *e = g->espeak;

    if (!e)
        return;
    dlclose(e->lib);
    free(e);
    g->espeak = NULL;
}

/* Replace every occurrence of from with to, in place semantics via a new string. */
static char *replace_all(char *s, const char *from, const char *to)
{
    pn_text_buf b = { 0 };
    size_t fl = strlen(from);
    const char *p = s;

    pn_tb_puts(&b, "");
    while (*p) {
        if (strncmp(p, from, fl) == 0) {
            pn_tb_puts(&b, to);
            p += fl;
        } else {
            pn_tb_putc(&b, *p++);
        }
    }
    free(s);
    return b.s;
}

/* "X" + U+0329 (syllabic) -> "ᵊX", as misaki rewrites (\S)\u0329. */
static char *syllabic_schwa(char *s)
{
    pn_text_buf b = { 0 };
    const char *p = s, *prev = NULL;
    uint32_t cp;
    size_t n;

    pn_tb_puts(&b, "");
    while ((n = g2p_utf8_next(p, &cp)) != 0) {
        if (cp == 0x329 && prev && *prev != ' ') {
            size_t plen = (size_t)(p - prev);
            b.len -= plen;
            pn_tb_puts(&b, "\xE1\xB5\x8A");
            pn_tb_putn(&b, prev, plen);
        } else if (cp != 0x329) {
            pn_tb_putn(&b, p, n);
        }
        prev = cp == 0x329 ? NULL : p;
        p += n;
    }
    free(s);
    return b.s;
}

/* misaki EspeakFallback: E2M replacements (longest first), syllabic marks, the accent rules. */
static char *espeak_to_misaki(pn_g2p *g, char *ps)
{
    static const char *e2m[][2] = {
        { "\xCA\x94\xCB\x8Cn\xCC\xA9", "\xCA\x94n" }, { "\xCA\x94n\xCC\xA9", "\xCA\x94n" },
        { "a^\xC9\xAA", "I" }, { "a^\xCA\x8A", "W" }, { "d^\xCA\x92", "\xCA\xA4" }, { "e^\xC9\xAA", "A" },
        { "t^\xCA\x83", "\xCA\xA7" }, { "\xC9\x94^\xC9\xAA", "Y" }, { "\xC9\x99^l", "\xE1\xB5\x8Al" },
        { "\xCA\xB2o", "jo" }, { "\xCA\xB2\xC9\x99", "j\xC9\x99" }, { "\xCA\xB2", "" }, { "e", "A" },
        { "\xC9\x9A", "\xC9\x99\xC9\xB9" }, { "r", "\xC9\xB9" }, { "x", "k" }, { "\xC3\xA7", "k" },
        { "\xC9\x90", "\xC9\x99" }, { "\xC9\xAC", "l" }, { "\xCC\x83", "" },
    };

    for (size_t i = 0; i < sizeof(e2m) / sizeof(e2m[0]); i++)
        ps = replace_all(ps, e2m[i][0], e2m[i][1]);
    ps = syllabic_schwa(ps);
    if (g->british) {
        ps = replace_all(ps, "e^\xC9\x99", "\xC9\x9B\xCB\x90");
        ps = replace_all(ps, "i\xC9\x99", "\xC9\xAA\xC9\x99");
        ps = replace_all(ps, "\xC9\x99^\xCA\x8A", "Q");
    } else {
        ps = replace_all(ps, "o^\xCA\x8A", "O");
        ps = replace_all(ps, "\xC9\x9C\xCB\x90\xC9\xB9", "\xC9\x9C\xC9\xB9");
        ps = replace_all(ps, "\xC9\x9C\xCB\x90", "\xC9\x9C\xC9\xB9");
        ps = replace_all(ps, "\xC9\xAA\xC9\x99", "i\xC9\x99");
        ps = replace_all(ps, "\xCB\x90", "");
    }
    ps = replace_all(ps, "o", "\xC9\x94");
    return replace_all(ps, "^", "");
}

static char *espeak_word(pn_g2p *g, const char *word)
{
    g2p_espeak *e = g->espeak;
    const void *ptr = word;
    pn_text_buf b = { 0 };

    pn_tb_puts(&b, "");
    while (ptr) {
        const char *ps = e->to_phonemes(&ptr, ESPEAK_CHARS_UTF8, ESPEAK_IPA_TIE);
        if (!ps)
            break;
        if (b.len)
            pn_tb_putc(&b, ' ');
        pn_tb_puts(&b, ps);
    }
    if (!b.len) {
        free(b.s);
        return NULL;
    }
    return espeak_to_misaki(g, b.s);
}

char *g2p_fallback_word(pn_g2p *g, const char *word)
{
    char *ps;

    if (g->fallback == PN_G2P_FALLBACK_NONE)
        return NULL;
    if (g->espeak && (ps = espeak_word(g, word)) != NULL)
        return ps;
    if (g->fallback != PN_G2P_FALLBACK_SPELL && (ps = g2p_nrl_word(word)) != NULL)
        return ps;
    return g2p_spell_letters(g, word);
}
