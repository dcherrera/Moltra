/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert_tok.c
 * @brief  The VoiceChat converter's three tokenizers:
 *         - the LLM byte-level BPE from tokenizer.json -> tokenizer.ggml.* (gpt2 model, tekken pre-tokenizer:
 *           the published Split regex is Mistral-Nemo's), added tokens CONTROL when special, ids the vocab
 *           leaves empty "[PAD<id>]" UNUSED;
 *         - the RNN-T SentencePiece model as bytes (voicechat.rnnt.tokenizer_model) + its 1,024 pieces;
 *         - the TTS character vocabulary, built as the reference builds it: every vocab token that is exactly one
 *           character (Unicode code point), ordered by token id (voicechat.tts.char_vocab + char_token_ids).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "voicechat_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"

enum { TT_NORMAL = 1, TT_USER_DEFINED = 4, TT_CONTROL = 3, TT_UNUSED = 5 };

static const jr_value *vocab_of(const vcc_model *m)
{
    return jr_object_get(jr_object_get(m->tok, "model"), "vocab");
}

int vcc_token_id(const vcc_model *m, const char *text)
{
    const jr_value *v = jr_object_get(vocab_of(m), text);
    if (jr_kind(v) == JR_NUMBER)
        return (int)jr_as_number(v, -1);
    const jr_value *added = jr_object_get(m->tok, "added_tokens");
    for (int i = 0; i < jr_array_len(added); i++) {
        const jr_value *a = jr_array_get(added, i);
        const char *c = jr_as_string(jr_object_get(a, "content"));
        if (c && strcmp(c, text) == 0)
            return (int)jr_as_number(jr_object_get(a, "id"), -1);
    }
    return -1;
}

/* 1 when `s` is exactly one UTF-8 encoded code point. */
static int one_code_point(const char *s)
{
    const unsigned char *u = (const unsigned char *)s;
    size_t n = strlen(s);
    if (n == 0)
        return 0;
    size_t want = u[0] < 0x80 ? 1 : (u[0] & 0xe0) == 0xc0 ? 2 : (u[0] & 0xf0) == 0xe0 ? 3 : (u[0] & 0xf8) == 0xf0 ? 4 : 0;
    return want && n == want;
}

static int llm_bpe(const vcc_model *m, ft_gguf_kv_buffer *kv, int n_vocab)
{
    const jr_value *vocab = vocab_of(m), *merges = jr_object_get(jr_object_get(m->tok, "model"), "merges");
    const jr_value *added = jr_object_get(m->tok, "added_tokens");
    const char **tok = calloc((size_t)n_vocab, sizeof(*tok));
    char **own = calloc((size_t)n_vocab, sizeof(*own));
    int32_t *type = calloc((size_t)n_vocab, sizeof(*type));
    int nm = jr_array_len(merges), rc = -1;
    char **mg = calloc((size_t)(nm > 0 ? nm : 1), sizeof(*mg));
    if (!tok || !own || !type || !mg || jr_kind(vocab) != JR_OBJECT)
        goto out;
    for (int i = 0; i < jr_object_member_count(vocab); i++) {
        int id = (int)jr_as_number(jr_object_value_at(vocab, i), -1);
        if (id < 0 || id >= n_vocab) {
            fprintf(stderr, "voicechat_convert: tokenizer id %d outside vocab_size %d\n", id, n_vocab);
            goto out;
        }
        tok[id] = jr_object_key_at(vocab, i);
        type[id] = TT_NORMAL;
    }
    for (int i = 0; i < jr_array_len(added); i++) {
        const jr_value *a = jr_array_get(added, i);
        int id = (int)jr_as_number(jr_object_get(a, "id"), -1);
        const char *c = jr_as_string(jr_object_get(a, "content"));
        if (id < 0 || id >= n_vocab || !c)
            goto out;
        tok[id] = c;
        type[id] = jr_as_bool(jr_object_get(a, "special"), false) ? TT_CONTROL : TT_USER_DEFINED;
    }
    for (int id = 0; id < n_vocab; id++) {
        if (tok[id])
            continue;
        if (!(own[id] = malloc(24)))
            goto out;
        snprintf(own[id], 24, "[PAD%d]", id);
        tok[id] = own[id];
        type[id] = TT_UNUSED;
    }
    for (int i = 0; i < nm; i++) {
        const jr_value *p = jr_array_get(merges, i);
        const char *s = jr_as_string(p), *a = jr_as_string(jr_array_get(p, 0)), *b = jr_as_string(jr_array_get(p, 1));
        size_t len = s ? strlen(s) + 1 : (a && b ? strlen(a) + strlen(b) + 2 : 0);
        if (!len || !(mg[i] = malloc(len)))
            goto out;
        if (s)
            memcpy(mg[i], s, len);
        else
            snprintf(mg[i], len, "%s %s", a, b);
    }
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.pre", "tekken");
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.tokens", tok, (uint64_t)n_vocab);
    pn_gguf_kv_add_arr(kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, (uint64_t)n_vocab);
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.merges", (const char *const *)mg, (uint64_t)nm);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_bos_token", false);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_eos_token", false);
    rc = 0;
out:
    for (int i = 0; own && i < n_vocab; i++)
        free(own[i]);
    for (int i = 0; mg && i < nm; i++)
        free(mg[i]);
    free(own);
    free(mg);
    free(tok);
    free(type);
    if (rc != 0)
        fprintf(stderr, "voicechat_convert: cannot read the LLM tokenizer (tokenizer.json)\n");
    return rc;
}

static int char_vocab(const vcc_model *m, ft_gguf_kv_buffer *kv, int n_vocab, int want_chars)
{
    const jr_value *vocab = vocab_of(m);
    const char **by_id = calloc((size_t)n_vocab, sizeof(*by_id));
    const char **chars = calloc((size_t)n_vocab, sizeof(*chars));
    int32_t *ids = calloc((size_t)n_vocab, sizeof(*ids));
    int n = 0, rc = -1;
    if (!by_id || !chars || !ids)
        goto out;
    for (int i = 0; i < jr_object_member_count(vocab); i++) {
        int id = (int)jr_as_number(jr_object_value_at(vocab, i), -1);
        const char *s = jr_object_key_at(vocab, i);
        if (id >= 0 && id < n_vocab && one_code_point(s))
            by_id[id] = s;
    }
    for (int id = 0; id < n_vocab; id++) {
        if (!by_id[id])
            continue;
        chars[n] = by_id[id];
        ids[n++] = id;
    }
    if (want_chars >= 0 && n != want_chars) {
        fprintf(stderr, "voicechat_convert: %d single-character tokens, the char embedding has %d rows + pad\n", n,
                want_chars);
        goto out;
    }
    pn_gguf_kv_add_arr_str(kv, "voicechat.tts.char_vocab", chars, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, "voicechat.tts.char_token_ids", GGUF_TYPE_INT32, ids, (uint64_t)n);
    rc = 0;
out:
    free(by_id);
    free(chars);
    free(ids);
    return rc;
}

static int rnnt(const vcc_model *m, ft_gguf_kv_buffer *kv)
{
    size_t len = 0;
    unsigned char *model = (unsigned char *)vcc_read_file(m->dir, "rnnt_tokenizer/tokenizer.model", &len);
    char *vj = vcc_read_file(m->dir, "rnnt_tokenizer/vocab.json", NULL);
    jr_value *v = vj ? jr_parse(vj) : NULL;
    int n = jr_array_len(v), rc = -1;
    const char **pieces = calloc((size_t)(n > 0 ? n : 1), sizeof(*pieces));
    if (model && len && v && n > 0 && pieces) {
        rc = 0;
        for (int i = 0; i < n && rc == 0; i++)
            rc = (pieces[i] = jr_as_string(jr_array_get(v, i))) ? 0 : -1;
    }
    if (rc == 0) {
        pn_gguf_kv_add_arr(kv, "voicechat.rnnt.tokenizer_model", GGUF_TYPE_UINT8, model, (uint64_t)len);
        pn_gguf_kv_add_arr_str(kv, "voicechat.rnnt.pieces", pieces, (uint64_t)n);
    } else {
        fprintf(stderr, "voicechat_convert: cannot read rnnt_tokenizer/tokenizer.model + vocab.json\n");
    }
    free(pieces);
    jr_free(v);
    free(vj);
    free(model);
    return rc;
}

int vcc_tokenizers(const vcc_model *m, ft_gguf_kv_buffer *kv)
{
    int n_vocab = (int)jr_as_number(jr_object_get(m->llm_cfg, "vocab_size"), 0);
    fs_tensor_info *ce = fs_get_info(m->st, "tts_model.tts_model.embed_subword.embed_tokens.weight");
    int want = ce && ce->ndim == 2 ? (int)ce->shape[0] - 1 : -1; /* rows = chars + the pad row */
    fs_free_info(ce);
    if (n_vocab <= 0) {
        fprintf(stderr, "voicechat_convert: LLM config.json lacks vocab_size\n");
        return -1;
    }
    return llm_bpe(m, kv, n_vocab) || char_vocab(m, kv, n_vocab, want) || rnnt(m, kv) ? -1 : 0;
}
