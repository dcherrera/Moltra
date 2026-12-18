---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE
base_model: Qwen/Qwen4-35B-A3B
tags: [moltra, moltra-local, pantheon, pantheon-local, k80, ingot]
---

# Qwen4-35B-A3B — Moltra K80 build (Q8_0)

The files Moltra Local installs for **NVIDIA Tesla K80** boxes: three whole boards (6 GPUs), a
two-stage tensor-parallel trunk on four GPUs plus the engram on two.

| file | what | bytes |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf.ingot` | trunk, Ingot-coded (lossless) | 34,414,186,928 |
| `Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf.ingot` | engram shard, Ingot-coded (lossless) | 20,266,162,760 |

- **Our own Q8_0 conversion** of the BF16 weights of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
  made with Moltra's C converter (`tools/qwen4exp_convert`, deterministic across machines). Every tensor both
  files store as Q8_0 matches [ggml-org's published Q8_0 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
  byte for byte in the windows checked; metadata matches its headers.
- Both files are foundry `.ingot`: exact compression that decodes to the original GGUF shards, bit for bit.
  Moltra stores them coded; it decodes the trunk at load and reads the engram as is.
  - trunk → `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`, 37,305,351,424 bytes, sha256
    `cb6a31b58cb2ac2bf1298bcb8ff36f0d93fdd52cd7d284d59bbb9bce52296ed0`
  - engram → `Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, 21,760,487,616 bytes, sha256
    `ea47f4a372a415f16d3ffb635448ac7c1195679dcb6e95e9295246a7cf5cf5c3`
  The MTP layer is not included (Moltra does not use it for this model yet).
- Measured on Pantheon, 6 K80 GPUs on three boards, one user: decode ~20.4 tok/s at 8k context; time to first
  token 139 s for a 10,423-token prompt. Context up to 1M tokens (Q8 KV) on the same hardware.

Moltra (formerly Pantheon): https://github.com/dcherrera/Moltra

## License

Apache License 2.0 (see `LICENSE`), the license of the original model:
https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE. Model © the Qwen team, Alibaba Cloud.
Quantized and Ingot-coded by TeamIDE; no change to the model's weights beyond Q8_0 quantization.
