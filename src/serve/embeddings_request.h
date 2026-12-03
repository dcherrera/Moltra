/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   embeddings_request.h
 * @brief  The wire half of POST /v1/embeddings: parse an OpenAI embeddings
 *         request and write its response. No model, no registry: the handler
 *         (openai_embeddings.h) runs the vectors in between.
 *
 * Request fields: `input` (a string or an array of strings, required),
 * `model`, `encoding_format` ("float", default, or "base64": little-endian
 * float32 bytes), `dimensions` (keep the first N components, re-normalised),
 * `user` (accepted, ignored). Token-id inputs are refused.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_EMBEDDINGS_REQUEST_H
#define PN_SERVE_EMBEDDINGS_REQUEST_H

#include <stdbool.h>

#include "json_reader.h"

/* OpenAI's own per-request input cap. */
#define PN_EMBED_MAX_INPUTS 2048

typedef struct {
    jr_value    *root;          /* owns every string below */
    const char **inputs;        /* n_inputs texts, in request order (malloc'd array) */
    int          n_inputs;
    const char  *model;         /* NULL when absent */
    bool         base64;        /* encoding_format == "base64" */
    int          dimensions;    /* 0 = the model's full dimension */
} pn_embed_request;

/* Why a request was refused: the OpenAI error triple the handler sends. */
typedef struct {
    const char *code;           /* e.g. "invalid_input", "unsupported_parameter" */
    const char *param;          /* the offending field, or NULL */
    const char *message;
} pn_embed_refusal;

/**
 * Parse a request body. On success fills *req (free with
 * pn_embed_request_free) and returns 0; on refusal fills *why and returns -1
 * (nothing to free). `dimensions` is range-checked against the model later.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_embed_request_parse(const char *body, pn_embed_request *req, pn_embed_refusal *why);

/** Free what pn_embed_request_parse allocated. NULL-safe. */
void pn_embed_request_free(pn_embed_request *req);

/**
 * Keep the first `keep` of `dim` components and re-normalise to unit length
 * (the Matryoshka `dimensions` contract). In place; keep == dim leaves v as is.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: yes
 */
void pn_embed_truncate(float *v, int dim, int keep);

/**
 * The response body: {"object":"list","data":[{"object":"embedding","index":i,
 * "embedding":...}],"model":...,"usage":{"prompt_tokens":N,"total_tokens":N}}.
 * `vecs` holds n vectors of `dim` floats. Floats print with 9 significant
 * digits, so they parse back to the same float32. Returns a malloc'd string
 * (caller frees), or NULL on OOM.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
char *pn_embed_response_json(const float *vecs, int n, int dim, bool base64,
                             const char *model, int prompt_tokens);

#endif /* PN_SERVE_EMBEDDINGS_REQUEST_H */
