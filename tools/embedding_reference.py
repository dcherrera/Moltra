#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
"""Reference vectors for tests/test_embed_model.c (offline oracle, never at runtime).

Embeds every line of tests/data/embedding_ref_texts.txt (a literal backslash-n
is a newline) with the Hugging Face checkpoint in float32 through
sentence-transformers, and writes the token ids and unit vectors the C test
compares against.

  pip install torch sentence-transformers
  tools/embedding_reference.py <hf-model-dir> tests/golden/qwen3_embedding_0.6b_ref.bin

Output (little-endian): b"PNEMBREF", u32 n_texts, u32 dim, then per text
u32 n_tokens + u32 ids[n_tokens], then f32 vectors[n_texts * dim].
"""
import os
import struct
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = os.path.join(HERE, "..", "tests", "data", "embedding_ref_texts.txt")


def load_texts(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").replace("\\n", "\n") for line in f if line.strip()]


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir, out_path = sys.argv[1], sys.argv[2]
    texts = load_texts(TEXTS)
    model = SentenceTransformer(model_dir, device="cpu",
                                model_kwargs={"torch_dtype": "float32"})
    # One text per call: no padding enters the reference.
    vecs = np.stack([model.encode([t], normalize_embeddings=True)[0] for t in texts])
    ids = [model.tokenizer(t)["input_ids"] for t in texts]

    with open(out_path, "wb") as f:
        f.write(b"PNEMBREF")
        f.write(struct.pack("<II", len(texts), vecs.shape[1]))
        for row in ids:
            f.write(struct.pack("<I", len(row)))
            f.write(struct.pack("<%dI" % len(row), *row))
        f.write(vecs.astype("<f4").tobytes())
    print("wrote %s: %d texts, dim %d, tokens %s" %
          (out_path, len(texts), vecs.shape[1], [len(r) for r in ids]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
