/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_engine.h
 * @brief  An ACE-Step 1.5 model directory as an engine model (PN_ARCH_ACESTEP, PN_CAP_MUSIC): the load the engine
 *         runs for a directory that holds the DiT part, the free, and the status figures (audio made, wall over
 *         audio seconds). pn_music_generate (moltra.h) runs on it.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_ENGINE_H
#define PN_ACESTEP_ENGINE_H

#include <stdint.h>

#include "../core/engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/** 1 when `path` is a directory with the ACE-Step DiT part (.gguf or .gguf.ingot). */
int pn_acestep_is_model_dir(const char *path);

/** The engine model for the directory (all four parts, CPU), or NULL with a log line. */
pn_model *pn_acestep_engine_load(const char *path, int threads);

/** pn_acestep_engine_load with the DiT side, the text encoder and the VAE on CUDA die `die` (-1: the CPU); NULL
 *  with a log line when the die refuses (the caller's load guard says so). */
pn_model *pn_acestep_engine_load_on(const char *path, int threads, int die);

/** 1 when the model's DiT side runs on a die. */
int pn_acestep_engine_on_die(const pn_model *model);

/** Free what the load made (the engine's pn_model_free calls it for PN_ARCH_ACESTEP). */
void pn_acestep_engine_free(pn_model *model);

/** Lyric tokens as the text encoder counts them (the 413 check against PN_ACE_LYRIC_MAX_TOKENS), or -1. */
int pn_acestep_engine_lyric_tokens(pn_model *model, const char *lyrics);

/** Bytes of the parts on disk; status figures (wall / audio seconds, last and median; audio seconds made). */
uint64_t pn_acestep_engine_bytes(const pn_model *model);
void pn_acestep_engine_rtf(const pn_model *model, double *last, double *p50, double *audio_total);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_ENGINE_H */
