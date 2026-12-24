# src/text: text front end for speech

| File | What it does |
|---|---|
| `text_norm` | English normaliser: numbers, ordinals, years, decimals, currency, percents, times, ranges, units, abbreviations and symbols to words; prosody punctuation kept |
| `sentences` | Paragraphs at blank lines, sentences at `. ! ? …` (not after titles, initials, dotted acronyms or inside numbers) |
| `g2p_en`, `g2p_lex` | English grapheme-to-phoneme for Kokoro (misaki `en` port): tokeniser, gold then silver lexicon read from the model file, `-s` / `-ed` / `-ing` morphology, stress rules, the by-next-word hand rules; no POS tagger (a heteronym takes its default reading) |
| `g2p_fallback` | Out-of-vocabulary words: espeak-ng when a system `libespeak-ng` loads at run time (`dlopen`, never linked; `PN_ESPEAK_LIB` names a file), else the NRL letter-to-sound rules, else spelling. Counted in `oov_words` |
| `g2p_nrl`, `g2p_nrl_rules` | The public-domain NRL Report 7948 rules (1976, as tabled in the 1985 `english.c`), mapped to misaki symbols |

The narration driver that uses these is `src/models/tts.c` (chunking, seeds, joins, pauses).

Tests: `tests/test_text_norm.c`, `tests/test_text_sentences.c`, `tests/test_g2p_en.c` (a small
lexicon file and a fake espeak-ng library, no model). With the model,
`tests/g2p_samples_check <kokoro.gguf> <pairs.tsv>` compares against reference phoneme strings.
