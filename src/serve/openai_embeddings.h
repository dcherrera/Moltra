/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_embeddings.h
 * @brief  POST /v1/embeddings: route the request to a loaded embedding model,
 *         embed every input on the model's CPU forward, answer in OpenAI's shape.
 *
 * Inputs run one at a time from position 0 under the model's generation lock,
 * so a vector never depends on the batch it arrived in or its order. Every
 * input is tokenized and length-checked before any is embedded. One
 * `[usage]` line per request (usage_record.h), id `embd-…`.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_OPENAI_EMBEDDINGS_H
#define PN_SERVE_OPENAI_EMBEDDINGS_H

#include "model_registry.h"

/**
 * Answer one POST /v1/embeddings on client_fd (the caller closes it).
 *
 * Thread-safe: yes (per-model lock)  Reentrant: yes  Signal-safe: no
 */
void oai_handle_embeddings(int client_fd, mr_registry *reg, const char *body);

#endif /* PN_SERVE_OPENAI_EMBEDDINGS_H */
