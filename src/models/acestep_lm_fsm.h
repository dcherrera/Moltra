/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm_fsm.h
 * @brief  Constrained decoding for the ACE-Step 5 Hz LM's chain of thought (plan phase): a state machine over the YAML
 *         fields in order bpm, caption, duration, keyscale, language, timesignature, then </think>. Field names are
 *         forced token by token; values come from fixed sets (bpm 30-300, duration 10-600, 70 keys, 51 languages,
 *         time signature 2/3/4/6), checked by token prefix; the caption is free text without audio codes and ends
 *         when a new line starts with a field name; a value the user gave is injected token by token. Ported from
 *         the C reference's metadata FSM (itself a port of the original's logits processor).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_LM_FSM_H
#define PN_ACESTEP_LM_FSM_H

#include "tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_TOK_IM_START 151644
#define PN_ACE_TOK_IM_END 151645
#define PN_ACE_TOK_THINK 151667
#define PN_ACE_TOK_THINK_END 151668
#define PN_ACE_TOK_CODE0 151669   /* <|audio_code_0|> */
#define PN_ACE_TOK_CODES 65535    /* code tokens in the vocabulary */

/** The YAML fields, in CoT order. */
typedef enum { PN_ACE_F_BPM, PN_ACE_F_CAPTION, PN_ACE_F_DURATION, PN_ACE_F_KEYSCALE, PN_ACE_F_LANGUAGE,
               PN_ACE_F_TIMESIG, PN_ACE_F_COUNT } pn_ace_field;

/** States: field f's name is 2f, its value 2f + 1; then these. */
enum { PN_ACE_FSM_THINK_END = 2 * PN_ACE_F_COUNT, PN_ACE_FSM_CODES, PN_ACE_FSM_DISABLED };

typedef struct {
    int *tok;
    int n;
} pn_ace_seq;

typedef struct {
    pn_ace_seq *v;
    int n;
} pn_ace_seqs;

typedef struct pn_ace_fsm {
    ft_tokenizer *tok;  /* borrowed */
    int vocab, newline;
    pn_ace_seq name[PN_ACE_F_COUNT];     /* "bpm:" ... tokenized */
    pn_ace_seqs vals[PN_ACE_F_COUNT];    /* allowed value token sequences (no caption set) */
    char *forced[PN_ACE_F_COUNT];        /* a value the user gave, or NULL */
    int state, name_pos, skip_caption;
    int *acc, n_acc, cap_acc;            /* value tokens so far */
    pn_ace_seq inject;                   /* forced value tokens still to come */
    int inject_pos;
    int caption_pending_newline, caption_ending;
    char pending[64];
    int n_pending;
} pn_ace_fsm;

/** Build the field names and value sets with the LM's tokenizer (`vocab` logits per row). 0 or -1. */
int pn_ace_fsm_init(pn_ace_fsm *m, ft_tokenizer *tok, int vocab);
void pn_ace_fsm_free(pn_ace_fsm *m);

/** Back to the first field (forced values and skip_caption are kept). */
void pn_ace_fsm_reset(pn_ace_fsm *m);

/** Force field f's value (not the caption): its set becomes this one value, injected when the field is reached. */
int pn_ace_fsm_force(pn_ace_fsm *m, pn_ace_field f, const char *value);

/** Mask logits[vocab] to the tokens the current state allows (-1e9 elsewhere). */
void pn_ace_fsm_mask(pn_ace_fsm *m, float *logits);

/** Advance by the token that was picked. */
void pn_ace_fsm_update(pn_ace_fsm *m, int token);

/** Plain text -> ids with the model's own encoder (byte-level BPE with its pre-split; inline specials stay text).
 *  malloc'd, count in *n; NULL on failure. */
int *pn_ace_encode(ft_tokenizer *tok, const char *text, int *n);

/** The bytes of token `id` (byte-level tokens decoded), malloc'd; NULL for an unknown id. */
char *pn_ace_decode_token(ft_tokenizer *tok, int id);

/** Token sequence of `full` after `prefix` (the value as it tokenizes after its field name); malloc'd, or NULL. */
int *pn_ace_fsm_strip(ft_tokenizer *tok, const char *full, const char *prefix, int *n);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_LM_FSM_H */
