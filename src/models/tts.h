/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts.h
 * @brief  Narration driver shared by the speech models: text -> paragraphs -> sentences ->
 *         (normalised) phonemes -> chunks -> audio, with the same voice, seed rule, joins and
 *         pauses for every chunk, handed out in order as each chunk is done.
 * @status None
 * @issues None
 * @todo   - [ ] Chatterbox half (one sentence per chunk + packing target, token cap, retries)
 *
 * Chunks (Kokoro): whole sentences of one paragraph packed while the phoneme count stays
 * <= the model's limit (510); an overlong sentence is cut at the last "!.?..." that fits,
 * else ":;", else ",-" (the reference's waterfall), else at a space, else hard.
 * Chunk k renders with noise seed splitmix64(seed + k), so a chunk re-renders identically.
 * Joins: each chunk's leading / trailing silence trimmed (keep 30 ms), then the pause before
 * it (sentence 300 ms, paragraph 700 ms, a cut inside a sentence 120 ms), a 10 ms
 * raised-cosine fade at every chunk edge. The audio handed to on_chunk, in order, is exactly
 * the result's pcm.
 * Low latency (opts low_latency, a backend with first_chunk): the first chunk takes at most
 * first_chunk phonemes (the same waterfall cut; a cut between words adds no pause beyond the
 * kept quiet) and each next chunk at most grow (default 2) times the phonemes of the one before
 * (at least first_chunk, at most the model's limit; with sentence_style the pieces of a cut sentence
 * are styled for the whole sentence), so speech starts after a short chunk and every
 * next chunk renders while the one before plays.
 * Sessions (a backend with session_new and turns): up to the turns' cap requests run at once, each on its
 * own state; every chunk renders alone under the model's turn, the request whose listener runs out of audio
 * first going next (a new request's first chunk is due PN_TTS_FIRST_AUDIO_S after it arrives), so each
 * request's audio is byte-identical to the same request alone.
 */
#ifndef PN_MODELS_TTS_H
#define PN_MODELS_TTS_H

#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"

#define PN_TTS_PAUSE_SENTENCE_MS 300
#define PN_TTS_PAUSE_PARAGRAPH_MS 700
#define PN_TTS_PAUSE_SPLIT_MS 120
#define PN_TTS_PAUSE_WORD_MS 0       /* a short first chunk cut between words: only the kept quiet */
#define PN_TTS_KEEP_MS 30.0
#define PN_TTS_FADE_MS 10.0
#define PN_TTS_SILENCE_DBFS (-50.0)
#define PN_TTS_MAX_CHARS 100000

/* pn_tts_opts, pn_tts_progress, pn_tts_chunk_fn, pn_tts_result, PN_TTS_NORM_*: include/moltra.h */

/* ---- the model half the driver calls ------------------------------------------------------ */

struct pn_voc_ops;
typedef struct pn_tts_backend pn_tts_backend;
struct pn_tts_backend {
    void *self;
    int rate;
    int max_phonemes;    /* per chunk, in phoneme symbols (code points) */
    int normalize_default;
    int first_chunk;     /* phonemes of a low-latency request's first chunk; 0 = it plans as any other */
    int grow;            /* a low-latency chunk takes at most grow x the phonemes of the one before (0 = 2) */
    int sentence_style;  /* 1: a low-latency piece of a sentence is styled for the whole sentence (style_n) */
    int on_die;          /* the weights and the net run on an accelerator (a device op table) */
    /** Prepare a request (voice, language). 0, or -1 with a reason. */
    int (*begin)(void *self, const pn_tts_opts *o, char *err, size_t cap);
    /** Phonemes of one sentence (malloc'd UTF-8; NULL on no memory); oov words added. */
    char *(*phonemize)(void *self, const char *sentence, const pn_tts_opts *o, int *oov);
    /** Render one chunk of phonemes (style_n: phonemes its style is picked for, 0 = its own); *pcm
     *  malloc'd. 0, or -1 with a reason. */
    int (*synth)(void *self, const char *phonemes, int style_n, const pn_tts_opts *o, uint64_t seed, float **pcm,
                 size_t *n, char *err, size_t cap);
    /** Preset voice ids (borrowed); may be NULL. */
    int (*voices)(void *self, const char ***ids, size_t *n);
    void (*close)(void *self);
    /** Several requests at once: session_new makes one request's own state (voice, lexicon), which begin,
     *  phonemize and synth then get as self; session_free drops it. NULL: one request at a time on self. */
    void *(*session_new)(void *self, char *err, size_t cap);
    void (*session_free)(void *session);
    /** The model's turns (tts_turns.h): admission per request, the device per chunk. NULL: none taken. */
    struct pn_tts_turns *turns;
};

/** splitmix64(x): the per-chunk seed rule. */
uint64_t pn_tts_chunk_seed(uint64_t seed, int k);

typedef struct {
    char *phonemes;      /* malloc'd */
    int pause_ms;        /* before this chunk (0 for the first) */
    int style_n;         /* phonemes the style is picked for (a low-latency piece of a sentence: the sentence's); 0 = its own */
} pn_tts_chunk;

/** Chunk a text for b (no audio): *out malloc'd, each phonemes malloc'd (pn_tts_chunks_free).
 *  Returns the chunk count, or -1 with a reason. */
int pn_tts_plan(const pn_tts_backend *b, const char *text, const pn_tts_opts *o, pn_tts_chunk **out,
                int *oov_words, char *err, size_t cap);
void pn_tts_chunks_free(pn_tts_chunk *c, int n);

/** Narrate text with b. 0; 1 if on_chunk stopped it (out holds the audio so far); -1 with a
 *  reason. on_chunk may be NULL. */
int pn_tts_drive(const pn_tts_backend *b, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk,
                 void *user, pn_tts_result *out, char *err, size_t cap);

/* ---- a loaded speech model ---------------------------------------------------------------- */

typedef struct pn_tts pn_tts;

/** Load a speech model file (kokoro GGUF or its .ingot) on the CPU. NULL with a reason. */
pn_tts *pn_tts_open(const char *path, char *err, size_t cap);
/** The same on another op table (NULL = the CPU one), e.g. a device backend's. */
pn_tts *pn_tts_open_ops(const char *path, const struct pn_voc_ops *ops, char *err, size_t cap);
void pn_tts_close(pn_tts *t);
const pn_tts_backend *pn_tts_backend_of(pn_tts *t);
int pn_tts_run(pn_tts *t, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
               pn_tts_result *out, char *err, size_t cap);
/** Preset voice ids (borrowed strings, valid while t is open). */
int pn_tts_presets(const pn_tts *t, const char ***ids, size_t *n);

/** Kokoro backend over a loaded model file on ops (NULL = CPU; tts_kokoro.c). NULL with a reason. */
pn_tts_backend *pn_tts_kokoro_backend(const char *path, const struct pn_voc_ops *ops, char *err, size_t cap);

struct pn_model;
/** Requests a model pn_load opened runs at once (tts_model.c): a Kokoro model sets its cap to want (clamped to
 *  [1, PN_TTS_MAX_SESSIONS]) and returns it; any other model 1 (one request at a time). */
int pn_tts_model_sessions(struct pn_model *m, int want);
/** Qwen3-TTS backend over a model pn_load opened (model->tts; tts_qwen3tts.c): x-vector voices from its voices
 *  dir. Borrows the model. NULL with a reason. */
pn_tts_backend *pn_tts_qwen3tts_backend(struct pn_model *m, char *err, size_t cap);

#endif /* PN_MODELS_TTS_H */
