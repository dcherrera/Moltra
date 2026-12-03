/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   embeddings_request.c
 * @brief  Parse an OpenAI embeddings request; write its response
 *         (see embeddings_request.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "embeddings_request.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "base64.h"
#include "json_writer.h"

static int refuse(pn_embed_refusal *why, const char *code, const char *param,
                  const char *message) {
    why->code = code;
    why->param = param;
    why->message = message;
    return -1;
}

/* `input`: one string, or an array of non-empty strings. */
static int parse_inputs(const jr_value *input, pn_embed_request *req, pn_embed_refusal *why) {
    if (!input)
        return refuse(why, "missing_required_parameter", "input", "'input' is required");
    if (jr_kind(input) == JR_STRING) {
        req->n_inputs = 1;
        req->inputs = malloc(sizeof(*req->inputs));
        if (!req->inputs)
            return refuse(why, "server_error", NULL, "out of memory");
        req->inputs[0] = jr_as_string(input);
    } else if (jr_kind(input) == JR_ARRAY) {
        int n = jr_array_len(input);
        if (n == 0)
            return refuse(why, "invalid_input", "input", "'input' must not be an empty array");
        if (n > PN_EMBED_MAX_INPUTS)
            return refuse(why, "invalid_input", "input",
                          "'input' holds more than 2048 items");
        req->inputs = calloc((size_t)n, sizeof(*req->inputs));
        if (!req->inputs)
            return refuse(why, "server_error", NULL, "out of memory");
        req->n_inputs = n;
        for (int i = 0; i < n; i++) {
            const jr_value *item = jr_array_get(input, i);
            if (jr_kind(item) != JR_STRING)
                return refuse(why, "unsupported_parameter", "input",
                              "'input' must be a string or an array of strings; "
                              "token-id inputs are not supported");
            req->inputs[i] = jr_as_string(item);
        }
    } else {
        return refuse(why, "unsupported_parameter", "input",
                      "'input' must be a string or an array of strings");
    }
    for (int i = 0; i < req->n_inputs; i++)
        if (!req->inputs[i] || !req->inputs[i][0])
            return refuse(why, "invalid_input", "input", "'input' must not contain empty strings");
    return 0;
}

static int parse_options(const jr_value *root, pn_embed_request *req, pn_embed_refusal *why) {
    const jr_value *model = jr_object_get(root, "model");
    if (model && jr_kind(model) != JR_NULL) {
        if (jr_kind(model) != JR_STRING)
            return refuse(why, "invalid_type", "model", "'model' must be a string");
        req->model = jr_as_string(model);
    }
    const jr_value *fmt = jr_object_get(root, "encoding_format");
    if (fmt && jr_kind(fmt) != JR_NULL) {
        const char *s = jr_as_string(fmt);
        if (s && strcmp(s, "base64") == 0)
            req->base64 = true;
        else if (!s || strcmp(s, "float") != 0)
            return refuse(why, "unsupported_parameter", "encoding_format",
                          "'encoding_format' must be 'float' or 'base64'");
    }
    const jr_value *dims = jr_object_get(root, "dimensions");
    if (dims && jr_kind(dims) != JR_NULL) {
        double d = jr_as_number(dims, -1.0);
        if (jr_kind(dims) != JR_NUMBER || d < 1.0 || d != floor(d) || d > 1e6)
            return refuse(why, "invalid_value", "dimensions",
                          "'dimensions' must be a positive integer");
        req->dimensions = (int)d;
    }
    return 0;
}

int pn_embed_request_parse(const char *body, pn_embed_request *req, pn_embed_refusal *why) {
    memset(req, 0, sizeof(*req));
    req->root = body ? jr_parse(body) : NULL;
    if (!req->root || jr_kind(req->root) != JR_OBJECT) {
        pn_embed_request_free(req);
        return refuse(why, "invalid_json", NULL, "the body is not a JSON object");
    }
    if (parse_inputs(jr_object_get(req->root, "input"), req, why) != 0 ||
        parse_options(req->root, req, why) != 0) {
        pn_embed_request_free(req);
        return -1;
    }
    return 0;
}

void pn_embed_request_free(pn_embed_request *req) {
    if (!req)
        return;
    free(req->inputs);
    req->inputs = NULL;
    jr_free(req->root);
    req->root = NULL;
}

void pn_embed_truncate(float *v, int dim, int keep) {
    if (!v || keep <= 0 || keep >= dim)
        return;
    double sum = 0.0;
    for (int i = 0; i < keep; i++)
        sum += (double)v[i] * v[i];
    if (sum <= 0.0)
        return;
    float inv = (float)(1.0 / sqrt(sum));
    for (int i = 0; i < keep; i++)
        v[i] *= inv;
}

static bool write_vector(json_writer *jw, const float *v, int dim, bool base64) {
    if (base64) {
        /* float32 little-endian, as OpenAI's base64 encoding is defined. */
        unsigned char *bytes = malloc((size_t)dim * 4);
        if (!bytes)
            return false;
        for (int i = 0; i < dim; i++) {
            uint32_t u;
            memcpy(&u, &v[i], 4);
            for (int b = 0; b < 4; b++)
                bytes[(size_t)i * 4 + b] = (unsigned char)(u >> (8 * b));
        }
        char *text = pn_base64_encode(bytes, (size_t)dim * 4);
        free(bytes);
        if (!text)
            return false;
        jw_string(jw, text);
        free(text);
        return true;
    }
    jw_raw(jw, "[");
    for (int i = 0; i < dim; i++)
        jw_printf(jw, i ? ",%.9g" : "%.9g", (double)v[i]);
    jw_raw(jw, "]");
    return true;
}

char *pn_embed_response_json(const float *vecs, int n, int dim, bool base64,
                             const char *model, int prompt_tokens) {
    json_writer jw;
    if (!vecs || n <= 0 || dim <= 0 || !jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < n; i++) {
        jw_printf(&jw, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":",
                  i ? "," : "", i);
        if (!write_vector(&jw, vecs + (size_t)i * dim, dim, base64)) {
            jw_free(&jw);
            return NULL;
        }
        jw_raw(&jw, "}");
    }
    jw_raw(&jw, "],\"model\":");
    jw_string(&jw, model ? model : "");
    jw_printf(&jw, ",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}",
              prompt_tokens, prompt_tokens);
    if (jw.oom) {
        jw_free(&jw);
        return NULL;
    }
    return jw.data;   /* ownership passes to the caller */
}
