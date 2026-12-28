/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_backend.h
 * @brief  The engine's transcription backend for POST /v1/audio/transcriptions: WAV bytes
 *         -> mono PCM (pn_audio_wav_decode) -> pn_asr_transcribe, pieces streamed as decoded.
 *
 * Serve installs it at start (oai_audio_set_backend). A model transcribes when it loaded as
 * a speech-recognition model (Qwen3-ASR).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_ASR_BACKEND_H
#define PN_SERVE_ASR_BACKEND_H

#include "openai_audio.h"

/** The backend (static storage). */
const pn_audio_backend *pn_asr_audio_backend(void);

#endif /* PN_SERVE_ASR_BACKEND_H */
