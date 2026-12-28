---
license: apache-2.0
license_link: https://huggingface.co/hexgrad/Kokoro-82M
base_model: hexgrad/Kokoro-82M
pipeline_tag: text-to-speech
tags: [moltra, moltra-local, tts, speech-synthesis, k80, mac, ingot]
---

# Kokoro-82M — Moltra build (.ingot)

The file Moltra installs to speak text, on a **Mac** CPU or a **NVIDIA Tesla K80** die.

- `kokoro-82m.gguf.ingot` — [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0 by hexgrad
  (revision `f3ff3571791e39611d31c381e3a41a3af07b4987`): the weights (`kokoro-v1_0.pth`, sha256
  `496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4`, 81.8 M parameters, F32), its 54 voice packs,
  `config.json` (sha256 `5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f`) and the English
  pronunciation lexicons of [hexgrad/misaki](https://github.com/hexgrad/misaki) (`fba12365`), converted to one GGUF by
  `moltra-convert kokoro` and stored as an [Ingot](https://github.com/dcherrera/Ingot) file.
  384,963,704 bytes, sha256 `c444955358edc97edccd7a4fdb77bf792e6165253a5bf4c600334b915499218f`.
- It decodes to exactly `kokoro-82m.gguf`: 384,897,408 bytes, sha256
  `bd422788aafc1e1e582e37cddb1a60f022a150c1ba316174d2934d8997ef862a`. Moltra reads the `.ingot` directly.
  The weights are F32, which Ingot version 7 stores uncoded, so the file is the GGUF's size.
- No weight is changed: every GGUF tensor is byte-equal to the original checkpoint.

**License:** Apache License 2.0 (see `LICENSE`), the license of the original model, its code and the misaki
lexicons. Model © hexgrad. Converted to GGUF and packed as Ingot by TeamIDE; the weights are unchanged.

Use: `moltra speak --model kokoro-82m.gguf.ingot --voice af_heart --text "Hello." --out hello.wav`, or load it in
Moltra Local and call `POST /v1/audio/speech`. Output is 24 kHz mono. English (American and British voices).

Moltra: https://github.com/dcherrera/Moltra
