/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts.h
 * @brief  Narration driver shared by the speech models: text -> paragraphs -> sentences ->
 *         (normalised) phonemes -> chunks -> audio, with the same voice, seed rule, joins and
 *         pauses for every chunk, handed out in order as each chunk is done.
 *
 * Chunks (Kokoro): whole sentences of one paragraph packed while the phoneme count stays
 * <= the model's limit (510); an overlong sentence is cut at the last "!.?..." that fits,
 * else ":;", else ",-" (the reference's waterfall), else at a space, else hard.
 * Chunk k renders with noise seed splitmix64(seed + k), so a chunk re-renders identically.
 * Joins: each chunk's leading / trailing silence trimmed (keep 30 ms), then the pause before
 * it (sentence 300 ms, paragraph 700 ms, a cut inside a sentence 120 ms), a 10 ms
 * raised-cosine fade at every chunk edge. The audio handed to on_chunk, in order, is exactly
 * the result's pcm.
 *
 * @status None
 * @issues None
 * @todo   - [ ] Chatterbox half (one sentence per chunk + packing target, token cap, retries)
 *         - [ ] Move pn_tts_opts / pn_tts_result into include/moltra.h with pn_model wiring
 */
#ifndef PN_MODELS_TTS_H
#define PN_MODELS_TTS_H

#include <stddef.h>
#include <stdint.h>

#define PN_TTS_PAUSE_SENTENCE_MS 300
#define PN_TTS_PAUSE_PARAGRAPH_MS 700
#define PN_TTS_PAUSE_SPLIT_MS 120
#define PN_TTS_KEEP_MS 30.0
#define PN_TTS_FADE_MS 10.0
#define PN_TTS_SILENCE_DBFS (-50.0)
#define PN_TTS_MAX_CHARS 100000

enum { PN_TTS_NORM_DEFAULT = 0, PN_TTS_NORM_ON = 1, PN_TTS_NORM_OFF = 2 };

typedef struct {
    const char *voice;          /* preset id ("af_heart", "af_bella,af_jessica" = mean); NULL = default */
    const void *voice_data;     /* a voice file (Chatterbox clones); unused by Kokoro */
    size_t voice_len;
    float speed;                /* Kokoro duration scale 0.5-2.0; 0 = 1.0 */
    float exaggeration, cfg_weight, temperature;  /* Chatterbox; 0 = model default */
    uint64_t seed;              /* 0 = random; chunk k uses splitmix64(seed + k) */
    int pause_sentence_ms, pause_paragraph_ms;    /* 0 = defaults; < 0 = no pause */
    int normalize_text;         /* PN_TTS_NORM_* */
    const char *lang;           /* "en-us" (default), "en-gb" */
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
    int rate;
    int chunks, oov_words, retries;
    double text_s, synth_s, audio_s;   /* RTF = synth_s / audio_s */
} pn_tts_result;

/* ---- the model half the driver calls ------------------------------------------------------ */

typedef struct pn_tts_backend pn_tts_backend;
struct pn_tts_backend {
    void *self;
    int rate;
    int max_phonemes;    /* per chunk, in phoneme symbols (code points) */
    int normalize_default;
    /** Prepare a request (voice, language). 0, or -1 with a reason. */
    int (*begin)(void *self, const pn_tts_opts *o, char *err, size_t cap);
    /** Phonemes of one sentence (malloc'd UTF-8; NULL on no memory); oov words added. */
    char *(*phonemize)(void *self, const char *sentence, const pn_tts_opts *o, int *oov);
    /** Render one chunk of phonemes; *pcm malloc'd. 0, or -1 with a reason. */
    int (*synth)(void *self, const char *phonemes, const pn_tts_opts *o, uint64_t seed, float **pcm,
                 size_t *n, char *err, size_t cap);
    /** Preset voice ids (borrowed); may be NULL. */
    int (*voices)(void *self, const char ***ids, size_t *n);
    void (*close)(void *self);
};

/** splitmix64(x): the per-chunk seed rule. */
uint64_t pn_tts_chunk_seed(uint64_t seed, int k);

typedef struct {
    char *phonemes;      /* malloc'd */
    int pause_ms;        /* before this chunk (0 for the first) */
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
void pn_tts_result_free(pn_tts_result *r);

/* ---- a loaded speech model ---------------------------------------------------------------- */

typedef struct pn_tts pn_tts;

/** Load a speech model file (kokoro GGUF or its .ingot) on the CPU. NULL with a reason. */
pn_tts *pn_tts_open(const char *path, char *err, size_t cap);
void pn_tts_close(pn_tts *t);
const pn_tts_backend *pn_tts_backend_of(pn_tts *t);
int pn_tts_synthesize(pn_tts *t, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
                      pn_tts_result *out, char *err, size_t cap);
/** Preset voice ids (borrowed strings, valid while t is open). */
int pn_tts_voices(const pn_tts *t, const char ***ids, size_t *n);

/** Kokoro backend over a loaded model file (tts_kokoro.c). NULL with a reason. */
pn_tts_backend *pn_tts_kokoro_backend(const char *path, char *err, size_t cap);

#endif /* PN_MODELS_TTS_H */
