/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_stage.h
 * @brief  The k80-stage layout's wire: a stage serve (PN_ZIMAGE_ROLE=stage: the text encoder and the VAE on its die)
 *         answers POST /internal/zimage/{encode,vae_encode,decode}; a DiT serve (PN_ZIMAGE_ROLE=dit,
 *         PN_ZIMAGE_STAGE=http://127.0.0.1:PORT) calls them over localhost for each image.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Bodies are raw native-endian floats (both ends run on one box), so an image split across the two processes is
 * the single-process image byte for byte:
 *   encode           body: the prompt (UTF-8)           reply: int32 n, int32 dim, then n * dim floats
 *   vae_encode?h=&w= body: planar RGB, 3 * h * w floats reply: the latent, latent_ch * h/8 * w/8 floats
 *   decode?lh=&lw=   body: the latent                   reply: planar RGB, 3 * 8lh * 8lw floats
 * Errors are 400 (a body of the wrong size, no stage model loaded) or 500, json like every route. The routes are
 * not in the gateway allow-list. A reply that stays silent PN_ZIMAGE_STAGE_TIMEOUT_MS (default 600000: the die's
 * first encode takes ~180 s) fails the call, so a lost reply fails the image instead of hanging it.
 */
#ifndef PN_SERVE_ZIMAGE_STAGE_H
#define PN_SERVE_ZIMAGE_STAGE_H

#include "../models/zimage.h"
#include "http_server.h"
#include "model_registry.h"

/** 1 when `path` (its query string aside) is one of the stage's routes. */
int oai_zimage_stage_path(const char *path);

/** POST /internal/zimage/(encode, vae_encode, decode): answered by the loaded stage-role Z-Image model. */
void oai_handle_zimage_stage(int client_fd, mr_registry *reg, const hs_request *req);

/** A stage over HTTP at `endpoint` ("http://host:port"), for zim_set_stage / zim_set_default_stage. The struct and
 *  its copy of the endpoint live until the process ends. NULL on a bad endpoint. */
const zim_stage *oai_zimage_stage_http(const char *endpoint);

#endif /* PN_SERVE_ZIMAGE_STAGE_H */
