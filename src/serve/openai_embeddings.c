/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_embeddings.c
 * @brief  POST /v1/embeddings handler (see openai_embeddings.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "openai_embeddings.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/pantheon.h"
#include "embeddings_request.h"
#include "gateway_mode.h"
#include "http_server.h"
#include "request_id.h"
#include "usage_record.h"

#define EMBD_ID_MAX 64

/* One request's tokenized inputs. */
typedef struct {
    uint32_t **ids;
    int       *n_ids;
    int        n;
    int        total_tokens;
} embed_batch;

static void embed_batch_free(embed_batch *b) {
    for (int i = 0; b->ids && i < b->n; i++)
        free(b->ids[i]);
    free(b->ids);
    free(b->n_ids);
}

/* The named model; a single loaded model also answers for any name outside
 * gateway mode (the chat route's rule). Sends the error and returns NULL. */
static mr_entry *embed_route(int client_fd, mr_registry *reg, const char *name) {
    mr_entry *entry = (name && name[0]) ? mr_acquire(reg, name) : mr_acquire(reg, NULL);
    if (!entry && name && name[0] && !pn_gateway_enabled() && mr_count(reg) == 1)
        entry = mr_acquire(reg, NULL);
    if (entry)
        return entry;
    if (mr_count(reg) == 0)
        hs_send_openai_error(client_fd, 503, "server_error", "no_models_loaded", NULL,
                             "no model is currently loaded");
    else
        hs_send_openai_error(client_fd, 404, "invalid_request_error", "model_not_found",
                             "model", "the requested model is not loaded (see GET /v1/models)");
    return NULL;
}

/* Tokenize every input and check each fits, before any compute. Returns 0, or
 * -1 after answering the client. */
static int embed_tokenize_all(int client_fd, pn_model *model, const pn_embed_request *req,
                              embed_batch *b) {
    b->ids = calloc((size_t)req->n_inputs, sizeof(*b->ids));
    b->n_ids = calloc((size_t)req->n_inputs, sizeof(*b->n_ids));
    if (!b->ids || !b->n_ids) {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
        return -1;
    }
    b->n = req->n_inputs;
    int max_tokens = pn_embed_max_tokens(model);
    for (int i = 0; i < req->n_inputs; i++) {
        int n = pn_embed_tokenize(model, req->inputs[i], &b->ids[i]);
        if (n <= 0) {
            hs_send_openai_error(client_fd, n == PN_EMBED_ENOMEM ? 500 : 400,
                                 "invalid_request_error", "invalid_input", "input",
                                 pn_embed_strerror(n));
            return -1;
        }
        if (n > max_tokens) {
            char msg[160];
            snprintf(msg, sizeof(msg), "input %d has %d tokens; this model embeds at most %d",
                     i, n, max_tokens);
            hs_send_openai_error(client_fd, 400, "invalid_request_error",
                                 "context_length_exceeded", "input", msg);
            return -1;
        }
        b->n_ids[i] = n;
        b->total_tokens += n;
    }
    return 0;
}

/* Embed the batch into vecs[n * dim] under the model's lock. Returns 0, or the
 * first failing pn_embed_error. */
static int embed_run(mr_entry *entry, const embed_batch *b, int dim, int keep, float *vecs) {
    int rc = PN_EMBED_OK;
    pthread_mutex_lock(&entry->gen_lock);
    for (int i = 0; i < b->n && rc == PN_EMBED_OK; i++) {
        float *v = vecs + (size_t)i * dim;
        rc = pn_embed_tokens(entry->model, entry->state, b->ids[i], b->n_ids[i], v);
        if (rc == PN_EMBED_OK && keep < dim) {
            pn_embed_truncate(v, dim, keep);
            memmove(vecs + (size_t)i * keep, v, (size_t)keep * sizeof(float));
        }
    }
    pthread_mutex_unlock(&entry->gen_lock);
    return rc;
}

/* Check the model embeds and `dimensions` fits it. Returns the output width,
 * or 0 after answering the client. */
static int embed_output_dim(int client_fd, const mr_entry *entry, int dimensions) {
    int dim = pn_embed_dim(entry->model);
    if (dim == 0 || !entry->state) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported",
                             "model", "this model is not an embedding model");
        return 0;
    }
    if (dimensions > dim) {
        char msg[96];
        snprintf(msg, sizeof(msg), "'dimensions' must be at most %d for this model", dim);
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "invalid_value",
                             "dimensions", msg);
        return 0;
    }
    return dimensions > 0 ? dimensions : dim;
}

/* Run the routed request and send the response. Returns the [usage] finish. */
static const char *embed_answer(int client_fd, mr_entry *entry, const pn_embed_request *req,
                                pn_usage_counts *usage) {
    int keep = embed_output_dim(client_fd, entry, req->dimensions);
    if (keep == 0)
        return "error";
    embed_batch b = {0};
    if (embed_tokenize_all(client_fd, entry->model, req, &b) != 0) {
        embed_batch_free(&b);
        return "error";
    }
    int dim = pn_embed_dim(entry->model);
    float *vecs = malloc((size_t)b.n * dim * sizeof(float));
    int rc = vecs ? embed_run(entry, &b, dim, keep, vecs) : PN_EMBED_ENOMEM;
    char *json = rc == PN_EMBED_OK
               ? pn_embed_response_json(vecs, b.n, keep, req->base64, entry->name, b.total_tokens)
               : NULL;
    const char *finish = "stop";
    if (json) {
        hs_send_json(client_fd, 200, json);
        usage->prompt = b.total_tokens;
        usage->choices = b.n;
    } else {
        int status = rc == PN_EMBED_EBACKEND ? 400 : 500;
        hs_send_openai_error(client_fd, status,
                             status == 400 ? "invalid_request_error" : "server_error",
                             status == 400 ? "model_not_supported" : "server_error", NULL,
                             rc == PN_EMBED_OK ? "out of memory" : pn_embed_strerror(rc));
        finish = "error";
    }
    free(json);
    free(vecs);
    embed_batch_free(&b);
    return finish;
}

void oai_handle_embeddings(int client_fd, mr_registry *reg, const char *body) {
    char id[EMBD_ID_MAX];
    pn_request_id_new("embd-", id, sizeof(id));
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL;
    pn_usage_counts usage = {0};

    pn_embed_request req;
    pn_embed_refusal why;
    if (pn_embed_request_parse(body, &req, &why) != 0) {
        hs_send_openai_error(client_fd, why.code && strcmp(why.code, "server_error") == 0 ? 500 : 400,
                             "invalid_request_error", why.code, why.param, why.message);
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        return;
    }
    mr_entry *entry = embed_route(client_fd, reg, req.model);
    if (!entry) {
        pn_usage_line_log(id, tenant, req.model, &usage, "error");
        pn_embed_request_free(&req);
        return;
    }
    const char *finish = embed_answer(client_fd, entry, &req, &usage);
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    pn_embed_request_free(&req);
}
