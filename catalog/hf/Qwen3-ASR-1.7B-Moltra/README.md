---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3-ASR-1.7B
base_model: Qwen/Qwen3-ASR-1.7B
pipeline_tag: automatic-speech-recognition
tags: [moltra, moltra-local, asr, speech-recognition, k80, mac, ingot]
---

# Qwen3-ASR-1.7B — Moltra build (BF16, .ingot)

The file Moltra installs for speech recognition, on a **NVIDIA Tesla K80** die or on a **Mac** CPU.

- `qwen3-asr-1.7b-bf16.gguf.ingot` — the BF16 weights of [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
  by the Qwen team (revision `7278e1e70fe206f11671096ffdd38061171dd6e5`), converted to one GGUF by
  `moltra-convert qwen3-asr` and stored as a lossless [Ingot](https://github.com/dcherrera/Ingot) file.
  2,691,515,352 bytes, sha256 `6a494690bfc6c5676408f2f076784f62a3d9c4b87ae6e61665e812858e330335`.
- It decodes to exactly `qwen3-asr-1.7b-bf16.gguf`: 4,082,084,384 bytes, sha256
  `ce407a879f52635b4958e927576e180773fb1acf43150487c05c7feb2c0f105d`. Moltra reads the `.ingot` directly.
- No weight is changed: all 707 GGUF tensors are byte-equal to the original safetensors
  (`model-00001-of-00002.safetensors` sha256 `a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6`,
  `model-00002-of-00002.safetensors` sha256 `6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc`).
  The checkpoint's `lm_head` equals its token embedding (tied) and is stored once.

**License:** Apache License 2.0 (see `LICENSE`), the license of the original model:
https://huggingface.co/Qwen/Qwen3-ASR-1.7B. Model © the Qwen team, Alibaba Cloud. Converted to GGUF and
packed as Ingot by TeamIDE; the weights are unchanged.

Measured on Moltra (2026-12-25 to 12-28), LibriSpeech 500-utterance subsets of test-clean / test-other, greedy:

| Where | WER clean / other | Real-time factor p50 / p95 (clean; other) |
|---|---|---|
| One K80 die (BF16 decoder, f32 SGEMM encoder) | 1.60 / 3.60 | 0.40 / 0.50; 0.39 / 0.48 |
| Apple M4 CPU (4 threads, Accelerate) | 1.60 / 3.60 | 0.43 / 0.68; 0.49 / 0.89 (a busy Mac) |
| Reference: llama.cpp BF16 (CPU) | 1.65 / 3.56 | — |

Published (Qwen, full test sets): 1.63 / 3.38. The CPU path was checked against llama.cpp clip by clip (19 of
20 transcripts identical; the one difference is a near-tie token).
Moltra: https://github.com/dcherrera/Moltra
