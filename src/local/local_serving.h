/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   local_serving.h
 * @brief  Which loaded model answers each capability on this box, a loaded row's live numbers, and the load
 *         cancel route:
 *           GET  /local/models/serving   {"serving":{"chat":id|null,"embeddings":id|null,"transcription":id|null}}
 *           POST /local/models/serving   {"capability","catalog_id"}: that loaded model answers it from now on
 *           POST /local/models/load/cancel {"catalog_id"}: stop the running load (local_load.h)
 *         A capability nobody chose is answered by the first loaded model that has it.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_LOCAL_SERVING_H
#define PN_LOCAL_SERVING_H

#include <stddef.h>
#include <stdint.h>

#include "../serve/http_server.h"
#include "../serve/json_writer.h"
#include "local_context.h"

/** The serving and cancel routes. 1 when handled (answered), else 0. */
int pn_local_serving_routes(int cfd, pn_local_ctx *ctx, const hs_request *req);

/**
 * The catalog id answering `capability` ("chat", "embeddings", "transcription") into out: the chosen one while
 * it is loaded, else the first loaded model with that capability. 0, or -1 (none loaded).
 */
int pn_local_serving_of(pn_local_ctx *ctx, const char *capability, char *out, size_t cap);

/**
 * A loaded row's live numbers: ,"capabilities":[...],"mem_bytes":N,"decode_tok_s":X,"rtf_p50":X,"rtf_last":X,
 * "serving":[...] (what this model answers now). 1, or 0 with nothing written when `catalog_id` is not in the
 * registry or its model reports no capability.
 */
int pn_local_write_row_stats(json_writer *jw, pn_local_ctx *ctx, const char *catalog_id);

/** The memory a loaded model holds (its row's mem_bytes), 0 when `name` is not in the registry. */
uint64_t pn_local_model_mem_bytes(pn_local_ctx *ctx, const char *name);

#endif /* PN_LOCAL_SERVING_H */
