/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   moltra.h
 * @brief  The public C API: opaque types, generation, sampling, multi-modal inference.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_H
#define PANTHEON_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Moltra (formerly Pantheon) — Pure C Model Hosting Engine
 *
 * Public API. All types are opaque — implementation hidden.
 * Supports GGUF and safetensors model formats.
 * Supports Llama, Qwen, Phi, Mistral, RWKV-X architectures.
 *
 * Text generation: pn_generate(), pn_stream(), pn_stream_tokens()
 * Multi-modal:    pn_infer(), pn_transcribe(), pn_synthesize(),
 *                 pn_describe(), pn_detect(), pn_embed(), pn_interp_frames(), pn_image_generate()
 */

/* Opaque types */
typedef struct pn_model pn_model;
typedef struct pn_state pn_state;

/* Output types for multi-modal inference */
typedef enum {
    PN_OUT_LOGITS,      /* Text token logits: float[n_vocab] */
    PN_OUT_EMBEDDING,   /* Embedding vector: float[n_embd] */
    PN_OUT_AUDIO,       /* Audio waveform: float[n_samples] */
    PN_OUT_BBOXES,      /* Bounding boxes: float[n_boxes * 6] (x1,y1,x2,y2,conf,class) */
    PN_OUT_MASK,        /* Segmentation mask: uint8[height * width] */
    PN_OUT_DEPTHMAP,    /* Depth map: float[height * width] */
} pn_output_type;

/* Tagged output from pn_infer() */
typedef struct {
    pn_output_type type;
    float *data;        /* Output buffer (caller frees via pn_output_free) */
    int    n;           /* Number of primary elements (vocab size, n_samples, n_boxes, etc.) */
    int    width;       /* Image width (vision outputs only, 0 otherwise) */
    int    height;      /* Image height (vision outputs only, 0 otherwise) */
} pn_output;

/*
 * Grammar-constrained decoding hook — OPT-IN.
 *
 * When a sampling call carries a non-NULL `tool_grammar` (below), the sampler
 * masks (logit = -INFINITY) every candidate token whose TEXT would take the
 * grammar state off a valid tool-call prefix, then advances the grammar by the
 * chosen token's text.  This forces the model's trained XML tool-call format
 * even under a heavy quant.  It is entirely device-agnostic (a CPU-side logit
 * mutation, like repeat_penalty) and depends only on this callback + an opaque
 * grammar state — the engine does not link the grammar module or the tokenizer
 * into the sampler.
 *
 * The hook is fully self-contained via callbacks, so the engine's sampler does
 * NOT link the grammar module or the tokenizer:
 *   - `st`         : opaque grammar state (a tg_state*, see tool_grammar.h).
 *   - `token_text` : id → UTF-8 text piece for a token (borrowed; NULL/empty →
 *                    the token is treated as always-allowed, a no-op).
 *   - `allowed`    : would appending this text keep a valid grammar prefix?
 *   - `advance`    : walk the grammar state forward by the chosen token's text.
 *   - `user`       : passed to token_text (e.g. the tokenizer/model handle).
 *   - `active`     : gates the mask.  While the model is still in the free
 *                    reasoning/prose region (no tool-call opener yet) the caller
 *                    leaves this 0 so NOTHING is masked (a legit prose answer is
 *                    never forced into a call); it flips to 1 once a tool-call
 *                    opener has appeared and the grammar has engaged.
 *   - `n_vocab`    : vocab bound for the scan.
 * When the whole hook pointer is NULL the sampler is byte-identical to a build
 * without this feature.
 */
typedef struct {
    void       *st;
    const char *(*token_text)(void *user, uint32_t id);
    int         (*allowed)(void *st, const char *text);   /* 1 = allowed */
    void        (*advance)(void *st, const char *text);
    void       *user;
    int         active;
    int         n_vocab;
    /* Optional self-refresh (may be NULL).  When set, the sampler calls it at
     * entry to recompute `active` from the current grammar state, so the hook
     * gates itself WITHOUT the caller refreshing `active` before every step.
     * This is what lets the BATCHED driver (which samples per-slot in its own
     * thread from the slot's copied sampling params) run the grammar correctly:
     * the driver never touches `active`, the hook refreshes it in-thread.  The
     * single-user path can also rely on it (it still refreshes externally too —
     * harmless).  Returns the new active value (1 = mask this step). */
    int         (*refresh)(void *st);
    /* Optional (may be NULL): has the grammar reached a COMPLETE tool call?
     * The BATCHED driver queries this AFTER advancing so it can finish the slot
     * the instant "</function>"/"</tool_call>" closes — the completion-stop for
     * the batched path (mirrors the single-user loop's break-on-complete), so a
     * forced call terminates right after the call instead of running to the
     * max_tokens budget.  Unused (NULL) in the single-user path (its serve loop
     * checks completion itself). */
    int         (*complete)(void *st);
    /* Optional (may be NULL): is a tool-call skeleton currently being emitted
     * under the grammar?  The BATCHED driver's AUTO reasoning-budget force-close
     * queries this so it never injects "</think>" mid-skeleton (which would
     * desync the grammar walk) — the batched twin of the single-user
     * sg_tg_in_call guard.  NULL → treated as "not in a call" (the single-user
     * path checks in_call itself and leaves this NULL). */
    int         (*in_call)(void *st);
    /* Optional (may be NULL): tell the grammar its reasoning close was INJECTED
     * by the serve's reasoning-budget force-close, not chosen by the model.  The
     * grammar cannot tell the two apart on its own — the injected "</think>" is
     * fed through `advance` like any other text — so it would compel the tool
     * opener from the very next char, while the model is still mid-sentence, and
     * the rest of its thought (often a complete call) lands inside a parameter
     * VALUE.  Called by the BATCHED driver once the injected close has drained;
     * the single-user loop calls the grammar directly.  NULL → the pre-fix
     * behavior (compel immediately). */
    void        (*reasoning_end_injected)(void *st);
    /* Fail-CLOSED policy (forced-mode hardening).  On a 0-survivor step (the mask
     * would leave NO legal token) the sampler must NOT fall open to the model's
     * own (garbage) top token — that is how empty/garbage calls escaped.  When
     * `fail_closed` is nonzero the sampler instead forces `forced_token` (an EOS /
     * end id supplied by the caller), terminating the generation cleanly rather
     * than emitting an out-of-grammar token.  EOS is always a safe closed exit
     * (the grammar guarantees a completed-or-abortable call, never a deadlock).
     * When `fail_closed` is 0 the sampler keeps the legacy fail-open behavior
     * (AUTO mode, or callers that did not set this) — so nothing regresses. */
    int         fail_closed;    /* 1 = force forced_token on 0-survivor */
    uint32_t    forced_token;   /* token forced on a 0-survivor step (EOS id) */
    /* Optional (may be NULL): may a token with NO text (an end token: EOS,
     * <|im_end|>) be drawn while the mask is active?  NULL = always, the
     * historical rule.  A "required" walk answers no before its call opens (the
     * turn must make a call) and yes inside it only when the call can still be
     * closed — the serve then closes it (tgj_closing_text). */
    int         (*end_allowed)(void *st);
    /* Optional (may be NULL): a private copy of the walk `st`, which the caller may
     * advance (advance) and query (refresh) without touching the live walk, and its
     * release. The batched MTP driver looks ahead over drafts with it, so speculation
     * stops before any row the mask would touch (batch_sched_spec.h). */
    void       *(*clone)(void *st);
    void        (*clone_free)(void *st);
    /* Optional (may be NULL = no steer, the sampler unchanged): on a masked
     * step the sampler hands this the text of the model's own top token (the
     * unmasked argmax) when `allowed` refuses it.  The grammar may then move
     * `st` so the mask that follows leaves only a forced continuation
     * (field_patterns: a refused close on a patterned value becomes the
     * pattern's next literal bytes, tg_steer).  Returns 1 when it moved `st`. */
    int         (*steer)(void *st, const char *text);
    /* Optional (may be NULL = never): has forced-mode reasoning ended on the walk
     * (the serve's sg_tg_forced_ended)?  The BATCHED driver asks after each token
     * it deposits and records the first ring position where it holds, so the
     * owner flips its emitter out of <think> at that token, not when the
     * driver's walk has already run ahead over a backlog (bs_slot_reasoning_ended). */
    int         (*reasoning_ended)(void *st);
} pn_tool_grammar_hook;

/* One entry of an OpenAI `logit_bias` map: a token id and the bias (nominally
 * -100..100) ADDED to that token's raw logit before any other sampling step. */
typedef struct {
    uint32_t token_id;
    float    bias;
} pn_logit_bias_entry;

/*
 * Per-token logprob sink (OpenAI `logprobs` / `top_logprobs`).
 *
 * OFF by default (NULL in pn_sampling_params).  When set, the sampler computes a
 * log-softmax over the RAW logits — before logit_bias, penalties, temperature,
 * top-k/top-p and the grammar mask — so the reported numbers are the model's own
 * distribution, which is what the OpenAI field means (they are NOT the
 * post-filter probabilities the draw was actually taken from).
 *
 *   - `n_top` : how many ALTERNATIVES to report per step (0..PN_LOGPROBS_MAX_TOP).
 *   - `emit`  : called once per sampled token with the chosen token's logprob and
 *               the top-`n_top` alternatives (descending logprob).  The arrays
 *               are borrowed and valid only for the duration of the call.
 *
 * INJECTED-TOKEN CONTRACT.  A caller that force-decodes a token it did not
 * sample (the reasoning-budget "</think>" close) must call `emit` for it with
 * `chosen_logprob = NAN` and `n_top = 0`.  The sink's record sequence is how a
 * consumer pairs logprobs with the emitted token stream, so a token that
 * silently produced no record would shift every later token's logprobs onto the
 * wrong text — the placeholder keeps the two aligned.
 */
#define PN_LOGPROBS_MAX_TOP 20

typedef struct {
    int   n_top;
    void (*emit)(void *user, uint32_t chosen, float chosen_logprob,
                 const uint32_t *top_ids, const float *top_logprobs, int n_top);
    void *user;
} pn_logprob_sink;

/* Sampling parameters */
typedef struct {
    float temperature;
    float top_p;
    int   top_k;
    float repeat_penalty;
    int   repeat_last_n;
    /* OFF by default (NULL).  Non-NULL → grammar-constrained tool decoding.
     * With it NULL, sample_token is byte-identical to before. */
    const pn_tool_grammar_hook *tool_grammar;

    /* ── OpenAI sampling fields (all default to "off" = 0, so a caller that
     * builds params with pn_sampling_defaults() is byte-identical to before) ── */

    /* OpenAI `presence_penalty` / `frequency_penalty`, applied over the same
     * recent-token window `repeat_last_n` feeds the repetition penalty:
     *   logit[t] -= frequency_penalty * count(t in window)
     *   logit[t] -= presence_penalty  * (count(t in window) > 0)
     * Unlike `repeat_penalty` (a SERVER default of 1.1) these are only ever
     * non-zero because the CLIENT asked for them, so — also unlike repeat_penalty
     * — they are applied on the greedy (temperature<=0) path too.  See the
     * ordering note in sample_token_core. */
    float presence_penalty;
    float frequency_penalty;

    /* OpenAI `logit_bias`: borrowed array of id→bias entries (NULL / 0 = off).
     * Added to the RAW logits first, before everything else. */
    const pn_logit_bias_entry *logit_bias;
    int                        n_logit_bias;

    /* OpenAI `seed`: when `rng_seeded` is non-zero the random draw comes from
     * `rng_state` (a per-request splitmix64/xorshift stream advanced in place)
     * instead of the process-global rand(), so the same request + seed replays
     * the same tokens.  Zero → the global RNG, byte-identical to before. */
    int      rng_seeded;
    uint64_t rng_state;

    /* OpenAI `logprobs` / `top_logprobs` (NULL = off). */
    const pn_logprob_sink *logprobs;

    /* A backend that hands the sampler a TOP-N row (-INFINITY outside the N it named)
     * gives a refill here: when the row cannot decide this draw exactly (the request's
     * top-k could reach past the N after penalties), the sampler calls it for the dense
     * row and samples that instead. NULL = rows are taken as given. Returns 0 on success. */
    int  (*dense_row)(void *ctx, float *logits, int n_vocab);
    void  *dense_ctx;
    /* Optional, with dense_row: fetch only PART of the dense row — every 16-entry
     * chunk i with need[i] != 0 (ids 16*i .. 16*i+15) is written into `logits` at
     * its ids, the rest is left as it was.  The grammar mask uses it to read just
     * the chunks holding allowed tokens instead of the whole row.  NULL = whole row
     * only.  Same ctx as dense_row.  Returns 0 on success. */
    int  (*dense_chunks)(void *ctx, const unsigned char *need, float *logits, int n_vocab);
    /* A uniform already drawn for the NEXT draw (0 = none; the default). Speculative
     * sampling sets it when a verify row past 0 needed the dense row after its draw: the
     * row defers WITH the draw and the next draw at that position consumes it, so the RNG
     * stream and the draw's distribution are plain decode's. */
    int   carried_uniform_set;
    float carried_uniform;
    /* Optional, with dense_row: count the RAW logit row `row` (0 = this step's, k = verify
     * row k) into bins on the device — counts[j] = logits whose bf16 order key lies in
     * [keys[j], keys[j-1]), counts[bins] = below keys[bins-1] (keys strictly descending).
     * Lets the sampler bound the mass outside a top-N row without the dense row
     * (sampler_topn_tail.h). Same ctx as dense_row. Returns 0 on success. */
    int  (*tail_counts)(void *ctx, int row, const uint32_t *keys, int bins, uint32_t *counts);
} pn_sampling_params;

/* Generation callback — called for each new token */
typedef void (*pn_token_callback)(const char *token, void *user_data);

/* Stop predicate — polled during generation; return non-zero to abort early. */
typedef int (*pn_stop_callback)(void *user_data);

/* Return default sampling parameters */
pn_sampling_params pn_sampling_defaults(void);

/* Load a model from GGUF or safetensors file */
pn_model* pn_load(const char *path);

/* ============================================================
 * Pre-flight admission control (MemoryAware layer)
 * ============================================================ */

/* Verdict of pn_admit: whether an n_tokens prefill can run as-is, must be
 * capped to a smaller window, or must be refused to protect the host. */
typedef enum {
    PN_ADMIT_FIT    = 0,   /* run it as requested                             */
    PN_ADMIT_CAPPED = 1,   /* run only the first *fit_tokens_out tokens        */
    PN_ADMIT_DENIED = 2,   /* refuse — host/die would be exhausted            */
} pn_admit_status;

/*
 * Decide whether to admit an n_tokens prefill for `model`, BEFORE any
 * memory-growing work starts. Engine-level so both the server (serve_generation)
 * and direct pn_model callers (evals / eval_ppl — the path that crash-looped)
 * are covered. Computes the projected host + per-die cost, compares against the
 * live memory state minus reserved headroom, and returns the verdict. On
 * PN_ADMIT_CAPPED, *fit_tokens_out (if non-NULL) receives the largest prefill
 * length that fits. Never allocates, never blocks. If the memory-watch layer is
 * not running it fails open on memory, but a prompt past the model's configured
 * window (pn_session_ctx_cap) is still PN_ADMIT_CAPPED to that window.
 *
 * Thread-safe: yes
 * Reentrant: yes
 */
pn_admit_status pn_admit(pn_model *model, int n_tokens, int *fit_tokens_out);

/*
 * The CONFIGURED per-session hard context cap for `model`, in tokens — the KV
 * ring / max_seq ceiling clamped to the model's trained context, i.e. what the
 * operator asked for (`--ctx-cap`). Returns 0 if unknown. Pure — never
 * allocates.
 *
 * This is the OPERATOR's number. Never hand it to a client: under memory
 * pressure admission enforces a smaller one — see pn_effective_ctx_window.
 *
 * Thread-safe: yes
 * Reentrant: yes
 */
int pn_session_ctx_cap(const pn_model *model);

/*
 * The EFFECTIVE per-session context window for `model`, in tokens — the
 * configured cap above AFTER the reactive memory ladder's runtime clamp.
 *
 * The two differ exactly when the ladder has shrunk the admitted prefill window
 * under memory pressure, and that difference is the whole reason this call
 * exists: advertising the configured cap while admission enforces a smaller one
 * gives a client a window the serve will then reject (and produced the
 * self-contradictory "prompt 70000 > session cap 131072" message, since
 * fixed). Everything a CLIENT is told — `context_window` on GET /v1/models and
 * GET /admin/models, `kv_cap` in a completion's usage object — comes from here.
 *
 * Returns 0 if unknown. Reads the live memwatch snapshot; never allocates.
 *
 * Thread-safe: yes
 * Reentrant: yes
 */
int pn_effective_ctx_window(const pn_model *model);

/* Free a loaded model */
void pn_model_free(pn_model *model);

/* Keep a loaded model's accelerator resident while it is idle (the serve's idle tick, PM 5).
 * Cheap and safe to call any time no generation is running on the model; a no-op for backends
 * with nothing to keep alive. Returns >= 0, or -1 when a keepalive failed (the next use then
 * re-arms as it always has). */
int pn_model_keepalive(pn_model *model);
/* Warm an accelerator-resident model once after load (re-arms idle families before the first
 * request). Returns 0, or <0 on failure (the model still serves). No-op elsewhere. */
int pn_model_warm(pn_model *model);

/* Create inference state for a model */
pn_state* pn_state_new(pn_model *model);

/* Free inference state */
void pn_state_free(pn_state *state);

/* Reset inference state (clear KV cache, reset position) */
void pn_state_reset(pn_state *state);

/*
 * Generate text from a prompt.
 *
 * Returns a newly allocated string (caller must free with free()).
 * Returns NULL on error.
 */
char* pn_generate(pn_model *model, pn_state *state,
                  const char *prompt, int max_tokens,
                  pn_sampling_params *params);

/*
 * Streaming generation — calls callback for each token.
 *
 * Returns number of tokens generated, or -1 on error.
 */
int pn_stream(pn_model *model, pn_state *state,
              const char *prompt, int max_tokens,
              pn_sampling_params *params,
              pn_token_callback callback, void *user_data);

/*
 * Streaming generation from pre-tokenized input.
 * Prefills from token array, then generates until EOS or max_tokens.
 * Does NOT add BOS — caller controls tokenization entirely.
 * Returns number of tokens generated, or -1 on error.
 */
int pn_stream_tokens(pn_model *model, pn_state *state,
                     const uint32_t *tokens, int n_tokens,
                     int max_tokens,
                     pn_sampling_params *params,
                     pn_token_callback callback, void *user_data);

/* --- Multi-modal inference API --- */

/*
 * Low-level forward pass returning typed output.
 * For text models, returns PN_OUT_LOGITS with float[n_vocab].
 * Caller must free result with pn_output_free().
 * Returns NULL on error.
 */
pn_output* pn_infer(pn_model *model, pn_state *state, uint32_t token);

/*
 * Batched prefill of `n_tokens` prompt tokens (an accelerator's batched path, e.g. the TT
 * card's), returning the LAST position's logits like pn_infer(). Returns NULL when no
 * batched path took the prompt (the state is then untouched and the caller runs pn_infer()
 * per token). Caller frees with pn_output_free().
 */
pn_output* pn_infer_prefill(pn_model *model, pn_state *state, const uint32_t *tokens,
                            int n_tokens);

/* Free a pn_output returned by pn_infer() */
void pn_output_free(pn_output *out);

/*
 * Speech-to-text: transcribe audio to text.
 * Returns newly allocated string (caller frees with free()).
 * Returns NULL if model does not support STT.
 */
char* pn_transcribe(pn_model *model, pn_state *state,
                    const float *audio_samples, int n_samples,
                    int sample_rate);

/* ---- Moltra Local in desktop mode: for a program on this machine ---- */

typedef struct {
    const char *listen_unix;      /* the socket (made 0600; keep its folder 0700) */
    const char *store_dir;        /* model store; its state/ folder holds the session registry */
    const char *catalog_url;      /* the signed catalog, as Moltra Local fetches it; NULL = the default */
    const char *unit_type;        /* the host CPU unit's type, NULL = "mac-cpu" */
    uint64_t mem_budget_bytes;    /* what loads may use, 0 = the RAM; a load that does not fit is refused */
    int threads;
} pn_local_desktop_opts;

/*
 * Serve Moltra Local's model routes (the /local/models/ family, /local/catalog, /local/hardware,
 * /admin/models/unload and the /v1/ API) on a unix socket with no pairing, keys, people,
 * relay, hosts or LAN discovery: the socket's mode is the access control (docs/local/README.md, Desktop
 * mode). Blocks until pn_local_desktop_stop. 0, or -1 with the reason in err.
 * Thread-safe: no (one per process). Reentrant: no. Signal-safe: no
 */
int pn_local_desktop_run(const pn_local_desktop_opts *opts, char *err, size_t err_cap);

/* Ask a running desktop serve to stop (drains, then returns from pn_local_desktop_run). Signal-safe: yes */
void pn_local_desktop_stop(void);

/* ---- Speech recognition (Qwen3-ASR) ---- */

typedef struct {
    const char *language;   /* force a language ("English"); NULL = the model detects it */
    const char *context;    /* free-text biasing (names, terms) in the system turn; NULL = none */
    int max_new_tokens;     /* 0 = 1024 */
    int no_repetition_fix;  /* 1 = keep the raw text (no reference repetition fix) */
} pn_asr_opts;

typedef struct {
    char *text;             /* the transcript (caller frees with pn_asr_result_free) */
    char language[32];      /* detected or forced language name, "" for none */
    int no_speech;          /* the model said "language None": no speech in the audio */
    int n_tokens;           /* tokens generated */
    double audio_s, encode_s, prefill_s, decode_s;
} pn_asr_result;

/* A piece of transcript text as it is decoded; nonzero stops the decode. */
typedef int (*pn_asr_delta_fn)(const char *piece, void *user);

/*
 * Transcribe mono float PCM (any rate; resampled to the model's). `opts` and `on_delta` may be NULL.
 * Returns 0 with `out` filled, or -1 (not a speech model, audio too long, bad input); the reason is logged.
 *
 * Thread-safe: no (one caller per state)  Reentrant: no  Signal-safe: no
 */
int pn_asr_transcribe(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                      const pn_asr_opts *opts, pn_asr_delta_fn on_delta, void *user, pn_asr_result *out);
void pn_asr_result_free(pn_asr_result *r);

/*
 * Live speech recognition (qwen3_asr_stream.c): the reference streaming re-feed. Audio is pushed as it is captured;
 * every interval_s of new audio (2 s) the stream re-decodes ALL its dictation audio with the previous output as an
 * assistant prefix (none for the first 2 chunks, then the output minus its last 5 tokens, backed off while that
 * would end inside a UTF-8 character). Wake mode decodes only the last window_s seconds, no prefix, and keeps no
 * older audio, so an armed stream costs the same each update; pn_asr_stream_dictate turns it into a dictation from
 * a point inside that window. pn_asr_stream_finish is an offline pn_asr_transcribe of the dictation audio.
 * The stream borrows `state` (the caller serializes every call on it with other users of the state).
 */
typedef struct pn_asr_stream pn_asr_stream;

enum { PN_ASR_STREAM_DICTATE = 0, PN_ASR_STREAM_WAKE = 1 };

typedef struct {
    int mode;            /* PN_ASR_STREAM_DICTATE (default) or PN_ASR_STREAM_WAKE */
    double interval_s;   /* new audio between re-decodes; 0 = 2.0 (the reference chunk) */
    double window_s;     /* wake: seconds each re-decode reads, the last ones; 0 = 3.0 */
} pn_asr_stream_opts;

typedef struct {
    const char *text;     /* the current transcript (the stream's; valid until its next call) */
    size_t stable_bytes;  /* leading bytes of text the next re-decode is fed as its prefix (kept verbatim) */
    int mode;             /* PN_ASR_STREAM_DICTATE or PN_ASR_STREAM_WAKE */
    int updates;          /* re-decodes the last push ran (0: it only buffered) */
    double audio_s;       /* audio pushed since open: the clock pn_asr_stream_dictate's start_s reads */
    double decode_ms;     /* wall time of the last push's re-decodes */
    double silence_s;     /* trailing low-energy audio (100 ms windows under 10 % of the loudest kept one) */
    double decoded_s;     /* the transcript covers the audio up to here (audio_s clock; behind it = not decoded yet) */
} pn_asr_stream_info;

/* NULL with the reason in err (not a speech model, a bad rate or options). opts may be NULL; the stream copies
 * its strings. Thread-safe: no. Reentrant: no. Signal-safe: no (likewise for every pn_asr_stream call). */
pn_asr_stream *pn_asr_stream_open(pn_model *model, pn_state *state, int sample_rate, const pn_asr_opts *opts,
                                  const pn_asr_stream_opts *stream_opts, char *err, size_t err_cap);
/* Append mono float PCM at the open rate. The re-decodes run (>= 0); -1 a decode failed; -2 the dictation audio
 * would pass the model's longest pass (nothing appended: finish and open another). */
int pn_asr_stream_push(pn_asr_stream *s, const float *pcm, size_t n);
/* push split in two, for a caller that decodes off the push: append buffers only (0, -1, or -2 as push); update runs
 * at most ONE re-decode, to the latest whole chunk (a decode that fell behind catches up in one pass; the live text
 * then differs from the reference loop's, finish does not). update returns its re-decodes (0 or 1) or -1. */
int pn_asr_stream_append(pn_asr_stream *s, const float *pcm, size_t n);
int pn_asr_stream_update(pn_asr_stream *s);
void pn_asr_stream_get(const pn_asr_stream *s, pn_asr_stream_info *out);
/* Wake -> dictate from start_s (pn_asr_stream_info.audio_s clock): the audio from there is kept and the next push
 * re-decodes it. 0, or -1 (start_s outside the kept window, or already dictating). */
int pn_asr_stream_dictate(pn_asr_stream *s, double start_s);
/* An offline pn_asr_transcribe of the dictation audio (wake mode: the kept window). 0, or -1. */
int pn_asr_stream_finish(pn_asr_stream *s, pn_asr_result *out);
void pn_asr_stream_close(pn_asr_stream *s);

/* WAV bytes -> mono float PCM (caller frees *pcm). 0, or a negative PN_WAV_* code. */
int pn_audio_wav_decode(const void *bytes, size_t n, float **pcm, size_t *n_out, int *sample_rate);

/* Resample mono float PCM to 16 kHz (caller frees *out). 0 or -1. */
int pn_audio_resample_16k(const float *in, size_t n, int rate, float **out, size_t *n_out);

/*
 * Text-to-speech: synthesize audio from text.
 * Writes audio samples to *out_samples (caller frees with free()).
 * Returns number of samples written, or -1 on error.
 * Returns -1 if model does not support TTS.
 */
int pn_synthesize(pn_model *model, pn_state *state,
                  const char *text, float **out_samples,
                  int *out_sample_rate);

/* ============================================================
 * Narration (text-to-speech models: Kokoro). Load with pn_load; pn_synthesize above is the
 * one-call form (default voice, options and seed).
 * ============================================================ */

enum { PN_TTS_NORM_DEFAULT = 0, PN_TTS_NORM_ON = 1, PN_TTS_NORM_OFF = 2 };

typedef struct {
    const char *voice;          /* preset id ("af_heart", "af_bella,af_jessica" = mean); NULL = default */
    const void *voice_data;     /* a voice file (cloned voices); unused by Kokoro */
    size_t voice_len;
    float speed;                /* Kokoro duration scale 0.5-2.0; 0 = 1.0 */
    float exaggeration, cfg_weight, temperature;  /* cloning models; 0 = model default */
    uint64_t seed;              /* 0 = random; chunk k uses splitmix64(seed + k) */
    int pause_sentence_ms, pause_paragraph_ms;    /* 0 = defaults (300 / 700); < 0 = no pause */
    int normalize_text;         /* PN_TTS_NORM_*: numbers etc. to words */
    const char *lang;           /* "en-us" (default), "en-gb" */
    int low_latency;            /* 1: a short first chunk, each next a few times the last (speech starts at once),
                                   on a model that has one (Kokoro); 0 = whole sentences packed to the model's limit */
} pn_tts_opts;

typedef struct {
    int k, n;            /* chunk k of n */
    const char *stage;   /* text | voice | synth | encode */
} pn_tts_progress;

/** One finished piece of audio (the pause before chunk k, then chunk k). Nonzero stops. */
typedef int (*pn_tts_chunk_fn)(const float *pcm, size_t n, int rate, const pn_tts_progress *p, void *user);

typedef struct {
    float *pcm;          /* mono */
    size_t n;
    int rate;            /* 24000 */
    int chunks, oov_words, retries;
    double text_s, synth_s, audio_s;   /* RTF = synth_s / audio_s */
} pn_tts_result;

/**
 * Narrate text with a loaded speech model: 0; 1 if on_chunk stopped it (out holds the audio so
 * far); -1 with the reason in err (also for a model that is not a speech model). on_chunk may be
 * NULL; o may be NULL (defaults). Free out with pn_tts_result_free.
 * Thread-safe: a Kokoro model runs up to its session cap of requests at once (the serve sets it from the
 * model's max sessions; default 1) and queues the rest; any other speech model one request at a time (the
 * caller serialises). Reentrant: no. Signal-safe: no
 */
int pn_tts_synthesize(pn_model *m, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
                      pn_tts_result *out, char *err, size_t err_cap);
void pn_tts_result_free(pn_tts_result *r);

/**
 * The model's preset voice ids: *ids malloc'd, each id malloc'd (free each, then the array).
 * 0 (with *n = 0 for a model with no presets), or -1 for a model that is not a speech model.
 */
int pn_tts_voices(const pn_model *m, char ***ids, size_t *n);

/*
 * Resample mono float PCM from rate_in to rate_out (any pair; Kaiser-windowed sinc, src/audio/resample.h).
 * *out is new (caller frees), *n_out = round(n * rate_out / rate_in). 0, or -1 on bad rates / no memory.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_resample(const float *in, size_t n, int rate_in, int rate_out, float **out, size_t *n_out);

/*
 * Attach a vision encoder (an llama.cpp-style "clip" mmproj GGUF) to a loaded
 * text model so pn_describe() can run. Returns 0 on success, negative on error.
 */
int pn_attach_vision(pn_model *model, const char *mmproj_path);

/*
 * Vision-language: describe an image given a text prompt.
 * Returns newly allocated string (caller frees with free()).
 * Returns NULL if model does not support VLM.
 */
char* pn_describe(pn_model *model, pn_state *state,
                  const uint8_t *image_rgb, int width, int height,
                  const char *prompt, int max_tokens,
                  pn_sampling_params *params);

/*
 * Streaming variant of pn_describe: same result, but as generation proceeds it
 * calls callback(full_text_so_far, user_data) after each token with the full
 * decoded text up to that point (not just the new token). Pass NULL to behave
 * exactly like pn_describe. If should_stop is non-NULL it is polled after each
 * generated token; returning non-zero ends generation early and returns the text
 * produced so far. Returns the final string (caller frees with free()).
 */
char* pn_describe_stream(pn_model *model, pn_state *state,
                         const uint8_t *image_rgb, int width, int height,
                         const char *prompt, int max_tokens,
                         pn_sampling_params *params,
                         pn_token_callback callback, void *user_data,
                         pn_stop_callback should_stop, void *stop_data);

/*
 * Vision-language decode from PRE-SUPPLIED image embeddings, skipping the
 * internal vision encode. Does exactly what pn_describe_stream does after the
 * encode: builds the <|vision_start|> + <|image_pad|> * n_img + <|vision_end|> +
 * prompt sequence, splices the supplied [n_img x embd_dim] decoder-space embeds
 * at the image-pad positions, batched-prefill, and generates. embd_dim must
 * equal the model's decoder embedding dimension. img_embds is NOT freed here
 * (the caller owns it), so an external (e.g. Core ML GPU) vision encoder can
 * supply them. callback / should_stop behave as in pn_describe_stream. Returns
 * newly allocated text (caller frees with free()); NULL on error.
 */
char* pn_describe_embeds(pn_model *model, pn_state *state,
                         const float *img_embds, int n_img, int embd_dim,
                         const char *prompt, int max_tokens,
                         pn_sampling_params *params,
                         pn_token_callback callback, void *user_data,
                         pn_stop_callback should_stop, void *stop_data);

/*
 * Run just the vision encoder for one RGB image, returning decoder-space
 * embeddings [n_img x n_embd] (caller frees *embeds_out). The vision half of
 * pn_describe_stream, split out so a bulk pipeline can stage embeds ahead of the
 * batched decode. Returns 0 on success, -1 on error.
 */
int pn_vision_encode_rgb(pn_model *model, const uint8_t *image_rgb, int width, int height,
                         float **embeds_out, int *n_img_out, int *embd_dim_out);

/* --- Continuous-batch VLM decode (bulk OCR throughput) --- */

/*
 * Prefill a state's KV cache from pre-supplied image embeddings (the ChatML
 * vision turn) and sample the first generated token, WITHOUT running the decode
 * loop. Leaves the state ready to be driven by the batch decoder below (or
 * pn_llama_forward_batch). Writes *first_tok_out and returns 0 on success, -1 on
 * error. img_embds is NOT freed (caller owns it).
 */
int pn_vlm_prefill_embeds(pn_model *model, pn_state *state,
                          const float *img_embds, int n_img, int embd_dim,
                          const char *prompt, pn_sampling_params *params,
                          uint32_t *first_tok_out);

/* Opaque continuous-batch decoder. */
typedef struct pn_batch_decoder pn_batch_decoder;

/* A finished page returned by the decoder: its id, its now-recyclable state, and
 * the decoded UTF-8 transcription (caller frees text with free()). */
typedef struct {
    int       page_id;
    pn_state *state;
    char     *text;
} pn_page_out;

/*
 * Create a decoder that batches up to max_batch prefilled sequences through
 * pn_llama_forward_batch, handling per-sequence sampling, EOS, and
 * detokenization. max_tokens caps each page's output. Returns NULL on error.
 */
pn_batch_decoder* pn_batch_decoder_new(pn_model *model, int max_batch,
                                       int max_tokens, const pn_sampling_params *params);
void pn_batch_decoder_free(pn_batch_decoder *d);

int  pn_batch_decoder_capacity(const pn_batch_decoder *d);   /* max_batch */
int  pn_batch_decoder_active(const pn_batch_decoder *d);      /* slots in use */

/*
 * Admit a prefilled sequence into a free slot. state must already be prefilled
 * (pn_vlm_prefill_embeds) and first_tok is that call's first_tok_out. Returns 0
 * on success, -1 if the decoder is full. The decoder borrows state until it is
 * handed back via a pn_page_out.
 */
int  pn_batch_decoder_admit(pn_batch_decoder *d, pn_state *state, int page_id,
                            uint32_t first_tok);

/*
 * Run ONE batched decode step over all active slots. Pages that finish (EOS or
 * max_tokens) this step are written to out[] (up to max_out) with their text and
 * their recyclable state; returns the number finished (>=0), or -1 if the model
 * does not support batched decode (caller should fall back). Call repeatedly
 * while pn_batch_decoder_active() > 0, admitting fresh pages into freed slots.
 */
int  pn_batch_decoder_step(pn_batch_decoder *d, pn_page_out *out, int max_out);

/*
 * Finalize ALL active slots with whatever they have decoded so far (early stop /
 * drain), returning the number written to out[] (up to max_out).
 */
int  pn_batch_decoder_flush(pn_batch_decoder *d, pn_page_out *out, int max_out);

/* ============================================================
 * Batched lossless speculative decode
 * ============================================================ */

/* Draft provider: given the accepted prefix generated so far for one sequence
 * (prefix[0..n_prefix-1], the model's real tokens), fill draft_out with up to
 * max_k proposed next tokens and return how many were produced (0..max_k).
 * Returning 0 means "no proposal" (that slot takes a single plain greedy step
 * this cycle). This is the seam where an external draft source plugs in. */
typedef int (*pn_draft_fn)(const uint32_t *prefix, int n_prefix,
                           uint32_t *draft_out, int max_k, void *user_data);

/*
 * Configure the decoder for batched speculative decode. max_k is the per-slot
 * draft width, min_accept_frac / probe_cycles drive the per-page fallback (after
 * probe_cycles speculative cycles a slot whose running acceptance fraction is
 * below min_accept_frac stops drafting and rides as a plain single-token slot).
 * REQUIRES the decoder's sampling temperature <= 0 (greedy): speculation is only
 * lossless for greedy decode, so this returns -1 for a sampling temperature.
 * Allocates the ragged verify scratch. Returns 0 on success, -1 on error.
 */
int  pn_batch_decoder_spec_config(pn_batch_decoder *d, int max_k,
                                  double min_accept_frac, int probe_cycles);

/*
 * Admit a prefilled sequence into a free slot with its own draft provider (as
 * pn_batch_decoder_admit, plus draft_fn/draft_ud). Pass draft_fn = NULL to admit
 * a plain (non-speculative) slot that still steps correctly under step_spec (it
 * rides as a K=1 block). Requires pn_batch_decoder_spec_config first. Returns 0
 * on success, -1 if full or not configured.
 */
int  pn_batch_decoder_admit_spec(pn_batch_decoder *d, pn_state *state, int page_id,
                                 uint32_t first_tok, pn_draft_fn draft_fn, void *draft_ud);

/*
 * Run ONE batched speculative decode step. Each active slot proposes up to max_k
 * drafts (via its draft_fn), all slots' [pending, drafts...] blocks are verified
 * in one pn_llama_verify_batch pass, and each slot greedily accepts the drafts
 * that already equal the model's own argmax, emitting the exact greedy
 * continuation. The emitted token stream is therefore BIT-IDENTICAL to plain
 * batched greedy decode (pn_batch_decoder_step) for ANY draft; drafts only change
 * how many tokens each verify pass yields. Finished pages (EOS / max_tokens) are
 * written to out[] (up to max_out); returns the number finished (>=0), or -1 if
 * the model does not support batched verify (caller falls back to plain step).
 */
int  pn_batch_decoder_step_spec(pn_batch_decoder *d, pn_page_out *out, int max_out);

/* Aggregate speculative-decode accounting since pn_batch_decoder_spec_config:
 * verify passes run, draft tokens proposed, and draft tokens accepted (any of
 * the out pointers may be NULL). */
void pn_batch_decoder_spec_stats(const pn_batch_decoder *d, long *passes,
                                 long *drafted, long *accepted);

/*
 * Object detection: find objects in an image.
 * Returns bounding boxes as float[n_boxes * 6]: x1, y1, x2, y2, confidence, class_id.
 * Caller frees returned array with free().
 * Returns NULL if model does not support detection.
 */
float* pn_detect(pn_model *model, pn_state *state,
                 const uint8_t *image_rgb, int width, int height,
                 float confidence_threshold, int *n_boxes_out);

/*
 * Text embeddings. A model embeds when its GGUF declares last-token pooling
 * (`<arch>.pooling_type` = 3, e.g. Qwen3-Embedding). A vector is the final
 * RMSNorm hidden state of the last token, after the tokenizer's EOS is
 * appended to the text, L2-normalised to unit length. Each text runs alone
 * from position 0, so a vector never depends on what else was embedded.
 */
typedef enum {
    PN_EMBED_OK           =  0,
    PN_EMBED_EINVAL       = -1,  /* NULL argument or empty text */
    PN_EMBED_EUNSUPPORTED = -2,  /* the model does not declare last-token pooling */
    PN_EMBED_ETOOLONG     = -3,  /* more tokens than the state's context window */
    PN_EMBED_ENOMEM       = -4,
    PN_EMBED_EBACKEND     = -5,  /* this placement has no embedding forward (CPU only) */
} pn_embed_error;

/* Human-readable text for a pn_embed_error. Never NULL. */
const char *pn_embed_strerror(int err);

/*
 * Vector length for an embedding model, else 0.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_embed_dim(const pn_model *model);

/*
 * Most tokens one text may have (EOS included): the state's context window.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_embed_max_tokens(const pn_model *model);

/*
 * Tokenize `text` the way pn_embed_tokens expects it: the model's tokenizer,
 * then EOS appended. *ids_out is malloc'd (caller frees with free()).
 * Returns the token count (> 0) or a negative pn_embed_error.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_embed_tokenize(pn_model *model, const char *text, uint32_t **ids_out);

/*
 * Embed one tokenized text into out[pn_embed_dim(model)]. Rewinds the state
 * to position 0 first and leaves it holding this text's KV. Returns PN_EMBED_OK or a
 * negative pn_embed_error.
 *
 * Thread-safe: no (one caller per state)  Reentrant: no  Signal-safe: no
 */
int pn_embed_tokens(pn_model *model, pn_state *state, const uint32_t *ids,
                    int n_ids, float *out);

/*
 * Tokenize and embed one text. Returns float[n_embd] (caller frees with
 * free()), or NULL if the model does not embed or the text cannot be embedded.
 *
 * Thread-safe: no (one caller per state)  Reentrant: no  Signal-safe: no
 */
float* pn_embed(pn_model *model, pn_state *state,
                const char *text, int *n_dims_out);

/* ============================================================
 * Embedding Moltra in another program
 *
 * Library rules: no exit() / abort() on the load and inference paths of the CPU and CUDA dense models (a
 * failure returns NULL or an error with its reason); nothing printed to stdout; log lines go to the function
 * set with pn_set_log_fn (default stderr). Process-wide state a program shares between loads: the CPU thread
 * pool (one, created by the first load, sized by pn_open's threads or PN_THREADS, freed with the last model),
 * host-RAM admission totals, the memory watch, the live load-progress slots (8) and the log sink. Several
 * models may be loaded at once; loads run one per thread at a time (progress and cancel are per thread).
 * Environment variables still tune the engine as they do for the CLI.
 * ============================================================ */

/** Receives every log line (no trailing newline). Called on the logging thread. */
typedef void (*pn_log_fn)(const char *line, void *user);

/**
 * Send log lines to `fn` (NULL = back to stderr). Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
void pn_set_log_fn(pn_log_fn fn, void *user);

/** Load progress: fraction 0..1 and a stage name ("open", "layers", "ready"). */
typedef void (*pn_load_progress_fn)(double fraction, const char *stage, void *user);

typedef struct {
    const char *profile;          /* "mac-bf16", "cpu", ...: a "mac-" / "cpu" profile loads on the CPU only;
                                   * "cpu-q8" makes the decoder's matrices Q8_0 at load (a "mac-" q8 one is refused);
                                   * NULL = the model's default placement */
    int threads;                  /* CPU threads for the shared pool if this load creates it; 0 = default */
    pn_load_progress_fn progress; /* may be NULL */
    void *user;
    const volatile int *cancel;   /* nonzero = stop: the load frees everything and returns NULL */
    int ctx_cap;                  /* context (KV ring) cap in tokens, 0 = the model's default; a speech model
                                   * cuts audio into passes that fit it */
} pn_open_opts;

/**
 * Load a model with options. NULL on failure (or cancel) with the reason in err. A cancel is seen before the
 * load, at every layer a loader reports, and before returning.
 * Thread-safe: yes (one load per thread). Reentrant: no. Signal-safe: no
 */
pn_model *pn_open(const char *path, const pn_open_opts *opts, char *err, size_t err_cap);

#define PN_CAP_CHAT       1u
#define PN_CAP_EMBED      2u
#define PN_CAP_TRANSCRIBE 4u
#define PN_CAP_SPEECH     8u   /* text to speech (pn_tts_synthesize) */
#define PN_CAP_IMAGE      16u   /* image generation: pn_image_generate (Z-Image) */
#define PN_CAP_INTERPOLATE 32u  /* frame interpolation: pn_interp_frames (RIFE) */
#define PN_CAP_MUSIC      64u   /* songs: pn_music_generate (ACE-Step) */

/** What a loaded model can do (PN_CAP_*). */
unsigned pn_model_caps(const pn_model *model);

typedef struct {
    const char *arch, *profile, *backend;  /* e.g. "qwen3", "mac-bf16", "cpu" */
    uint64_t weights_bytes;                /* the model file on disk */
    uint64_t host_bytes;                   /* host RAM the load admitted (weight copies) */
    int busy;                              /* a request is running */
    double decode_tok_s;                   /* last request (0 = none yet) */
    double rtf_last, rtf_p50;              /* transcription: wall / audio seconds (0 = none) */
    double audio_s_total;                  /* audio seconds transcribed since load */
    double s_per_frame_last;               /* frame interpolation: last request's wall seconds per frame */
    uint64_t frames_total;                 /* frames interpolated since load */
    const char *backend_note;              /* why the model is not where its profile asked ("" when it is),
                                            * e.g. a mac-metal profile that fell back to the CPU */
} pn_model_status;

/** Fill `out` for `model`. 0, or -1 for a NULL model. */
int pn_model_status_get(const pn_model *model, pn_model_status *out);

/* ============================================================
 * Music (PN_CAP_MUSIC): one song per call. A model directory opened with pn_open (ACE-Step 1.5: its DiT, text
 * encoder, VAE and LM parts) makes 48 kHz stereo. Status: rtf_last / rtf_p50 are wall over audio seconds (s per
 * minute of audio = rtf * 60), audio_s_total the audio made since load.
 * ============================================================ */

/** One song request (0 / NULL = the model decides). */
typedef struct {
    const char *prompt;           /* the caption: style, instruments, mood (required) */
    const char *lyrics;           /* NULL or "" = instrumental */
    const char *language, *key;   /* "en", "G major"; NULL = the planner picks */
    double duration_s;            /* 10 .. 600; 0 = the planner picks (30 s without a plan) */
    int bpm, time_sig;            /* 0 = the planner picks */
    uint64_t seed;
    int plan;                     /* 1: the LM plans the song; 0: DiT only */
    int steps;                    /* 0 = 8 */
    double shift;                 /* 0 = 3 */
    /* edit modes (need the model's VAE encoder; they run without the planner) */
    const char *task;             /* NULL or "text2music", "cover", "repaint", "extend" */
    const float *src_pcm;         /* cover / repaint / extend: the source, interleaved stereo 48 kHz */
    size_t src_n;                 /* its frames */
    double start_s, end_s;        /* repaint: the region (end 0 = the source end; outside the source = extend) */
    double strength;              /* cover: the share of the steps on the source, 0 .. 1 (0 = 1) */
    const float *ref_pcm;         /* a timbre reference (interleaved stereo 48 kHz; its first 30 s), or NULL */
    size_t ref_n;
} pn_music_req;

typedef struct {
    float *pcm;                   /* interleaved [n_frames][channels] */
    size_t n_frames;
    int channels, rate;
    char plan_yaml[512];          /* the fields the song was made with (CoT YAML) */
    int bpm, time_sig, n_codes;
    char key[32], language[16];
    double plan_s, encode_s, diffuse_s, decode_s;
} pn_music_result;

/** Progress: stage "plan" | "encode" | "diffuse" | "decode", done of total (0 = unknown). Nonzero stops. */
typedef int (*pn_music_progress_fn)(const char *stage, int done, int total, void *user);

#define PN_MUSIC_GEN_OK 0
#define PN_MUSIC_GEN_ERROR (-1)     /* err says why */
#define PN_MUSIC_GEN_STOPPED (-2)   /* the progress callback stopped it */
#define PN_MUSIC_GEN_INVALID (-3)   /* a field out of range (err says which) */

/**
 * Make one song. Returns a PN_MUSIC_GEN_* code; `out` is filled on PN_MUSIC_GEN_OK (free with
 * pn_music_result_free). One request at a time per model.
 * Thread-safe: no (one caller per model)  Reentrant: no  Signal-safe: no
 */
int pn_music_generate(pn_model *model, const pn_music_req *req, pn_music_progress_fn progress, void *user,
                      pn_music_result *out, char *err, size_t err_cap);
void pn_music_result_free(pn_music_result *r);
/*
 * Frame interpolation (RIFE 4.25, arch "rife"; PN_CAP_INTERPOLATE).
 */
typedef struct {
    const uint8_t *rgb0, *rgb1;  /* the two keyframes: RGB8 interleaved, width * height * 3 bytes each */
    int width, height;           /* 1 .. 4096 each */
    const float *times;          /* n_times in-between times, each in (0, 1) */
    int n_times;
    float scale;                 /* 1.0 (0 = 1.0); 0.5 for big motion */
} pn_interp_opts;

/** One in-between: frame i at time t (RGB8, valid during the call). Nonzero = cancel. */
typedef int (*pn_interp_frame_fn)(int i, float t, const uint8_t *rgb, void *user);

/**
 * The in-betweens of rgb0 -> rgb1 at opts->times, in order, to on_frame. The last two keyframes' Head
 * features are kept (by content), so consecutive gaps sharing a keyframe compute it once. One request at
 * a time per model; others wait.
 * @return 0, 1 when on_frame cancelled, or -1 with the reason in err (not an interpolation model, size,
 *         times or scale out of range, a backend failure)
 * Thread-safe: yes. Reentrant: no. Signal-safe: no
 */
int pn_interp_frames(pn_model *model, const pn_interp_opts *opts, pn_interp_frame_fn on_frame, void *user,
                     char *err, size_t err_cap);

/*
 * Image generation (Z-Image-Turbo, arch "zimage"; PN_CAP_IMAGE): text-to-image, image-to-image, inpaint.
 */
typedef struct {
    const char *prompt;
    int width, height;            /* multiples of 16, 256 .. the model's largest side */
    uint64_t seed;
    int steps;                    /* 0 = the model's own (the only count v1 takes) */
    const uint8_t *init_rgb;      /* image-to-image / inpaint: RGB8 interleaved, init_w * init_h * 3; NULL = t2i */
    int init_w, init_h;           /* resized to width x height when they differ (Lanczos, as diffusers) */
    double strength;              /* (0, 1]; 0 = the default (0.6 image-to-image, 1.0 inpaint) */
    const uint8_t *mask;          /* init_w * init_h, nonzero = repaint (needs init_rgb); NULL = none */
} pn_image_opts;

typedef struct {
    uint8_t *rgb;                 /* RGB8 interleaved, width * height * 3 (pn_image_result_free) */
    int width, height;
    uint64_t seed;
    double te_s, enc_s, dit_s, vae_s;   /* seconds: prompt, init encode, the steps, decode */
} pn_image_result;

/** Step k of n done (1-based). Nonzero = cancel. */
typedef int (*pn_image_step_fn)(int step, int n_steps, void *user);

/**
 * One image: the prompt's caption features, the steps (from the init when given), the decode; with a mask the
 * pixels outside it are the init's, byte for byte. One request at a time per model.
 * @return 0, 1 when on_step cancelled, or -1 with the reason in err (not an image model, size, strength, mask
 *         without an init, a backend failure)
 * Thread-safe: yes. Reentrant: no. Signal-safe: no
 */
int pn_image_generate(pn_model *model, const pn_image_opts *opts, pn_image_step_fn on_step, void *user,
                      pn_image_result *out, char *err, size_t err_cap);

/** Free what pn_image_generate put in r. NULL-safe. */
void pn_image_result_free(pn_image_result *r);

/** The most pixels one image may have on this model (the die profile's measured fit), or 0 for no limit of its own
 *  (the CPU, or not an image model). */
long pn_image_max_pixels(const pn_model *model);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_H */
