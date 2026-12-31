/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_audio_stream.h
 * @brief  Live transcription sessions: /v1/audio/transcriptions/sessions (Moltra, beside the OpenAI route).
 * @status complete
 * @issues None
 * @todo   None
 *
 *   POST   /v1/audio/transcriptions/sessions               json {model?, language?, prompt?, sample_rate (16000),
 *                                                          format pcm16le|f32le, mode dictate|wake, window_s (3),
 *                                                          interval_s (2), background (false)} -> 201 {id,
 *                                                          sample_rate, format, mode, interval_s, background}
 *   POST   /v1/audio/transcriptions/sessions/{id}/audio    raw mono PCM at sample_rate -> {text, stable_bytes,
 *                                                          updated, audio_s, decoded_s, decode_ms, silence_s, mode}
 *                                                          (background: answered at once, decoded after)
 *   POST   /v1/audio/transcriptions/sessions/{id}/dictate  json {start_s} -> {mode, audio_s} (wake -> dictate)
 *   POST   /v1/audio/transcriptions/sessions/{id}/finish   -> {text, language?, usage} (an offline decode), closed
 *   DELETE /v1/audio/transcriptions/sessions/{id}          -> 204
 * Live sessions per model: one, or the target's pool (a transcriber loaded with max_sessions > 1, a state each; their
 * passes take turns in arrival order); the next open is 429. A session idle PN_AUDIO_SESSION_IDLE_S (60) is dropped; a
 * session whose model was unloaded or reloaded is 404. Every engine call runs under the model's lock. Errors are
 * the OpenAI error shape.
 */
#ifndef PN_SERVE_OPENAI_AUDIO_STREAM_H
#define PN_SERVE_OPENAI_AUDIO_STREAM_H

#include "http_server.h"
#include "model_registry.h"
#include "openai_audio.h"

#define PN_AUDIO_MAX_SESSIONS 16
#define PN_AUDIO_SESSION_PATH "/v1/audio/transcriptions/sessions"

/* 1 when the request is for the session routes (method and path), else 0. */
int oai_audio_session_route(const hs_request *req);

/* The route through the registry: open routes by the body's model, the rest by the session's. */
void oai_handle_transcription_sessions(int client_fd, mr_registry *reg, const hs_request *req);

/* One request on an already routed model (the registry wrapper's core; tests call it with their own target).
 * `target` is the model for an open, or the one the session's id names. */
void oai_audio_session_request(int client_fd, const oai_audio_target *target, const hs_request *req);

/* The model name a session runs on, copied into out (for routing); 0, or -1 when there is no such session. */
int oai_audio_session_model(const char *id, char *out, size_t cap);

/* Drop every session (tests; shutdown). */
void oai_audio_sessions_reset(void);

#endif /* PN_SERVE_OPENAI_AUDIO_STREAM_H */
