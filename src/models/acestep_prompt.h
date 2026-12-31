/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_prompt.h
 * @brief  The two text prompts ACE-Step 1.5 conditions on, byte for byte as the reference builds them: the caption
 *         prompt the text encoder runs (instruction, caption, metas) and the lyric prompt whose tokens are looked
 *         up in the text encoder's embedding table. Instrumental songs use lyrics "[Instrumental]" and language
 *         "unknown".
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_PROMPT_H
#define PN_ACESTEP_PROMPT_H

#ifdef __cplusplus
extern "C" {
#endif

/** Instruction for a request planned by the LM (context from its audio codes). */
#define PN_ACE_INSTR_FROM_CODES "Generate audio semantic tokens based on the given conditions:"
/** Instruction for a DiT-only request (silence context). */
#define PN_ACE_INSTR_TEXT2MUSIC "Fill the audio semantic mask based on the given conditions:"
/** Instruction for a repaint (the masked region regenerated). */
#define PN_ACE_INSTR_REPAINT "Repaint the mask area based on the given conditions:"
/** Lyrics of an instrumental song. */
#define PN_ACE_INSTRUMENTAL "[Instrumental]"

/** The fields the prompts are made of. NULL / empty / 0 = not given ("N/A", or the default). */
typedef struct {
    const char *caption;
    const char *lyrics;       /* NULL or "" = instrumental */
    const char *language;     /* e.g. "en"; NULL = "unknown" */
    const char *key;          /* e.g. "G major" */
    const char *time_sig;     /* e.g. "4" */
    int bpm;
    double duration_s;        /* written as an int (truncated), as the reference does */
    int from_codes;           /* 1: the LM planned this song (its codes give the context) */
    const char *instruction;  /* the caption prompt's instruction; NULL: by from_codes */
} pn_ace_prompt_in;

/**
 * The caption prompt: "# Instruction\n<instr>\n\n# Caption\n<caption>\n\n# Metas\n- bpm: ...\n- timesignature:
 * ...\n- keyscale: ...\n- duration: N seconds\n<|endoftext|>\n". Returns a malloc'd string, or NULL.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
char *pn_ace_caption_prompt(const pn_ace_prompt_in *in);

/**
 * The lyric prompt: "# Languages\n<lang>\n\n# Lyric\n<lyrics><|endoftext|>". Instrumental (no lyrics, or lyrics
 * "[Instrumental]") forces the language to "unknown". Returns a malloc'd string, or NULL.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
char *pn_ace_lyric_prompt(const pn_ace_prompt_in *in);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_PROMPT_H */
