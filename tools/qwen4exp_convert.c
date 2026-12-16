/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert.c
 * @brief  CLI: Qwen4 Hugging Face BF16 checkpoint -> GGUF (pure Q8_0, or BF16 for checks).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <string.h>

#include "../src/convert/qwen4exp_convert.h"

static int usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --model DIR --out TRUNK.gguf [--engram SHARD2.gguf] [--mtp MTP.gguf]\n"
            "          [--bf16] [--metadata-only]\n"
            "       %s --model DIR --mtp MTP.gguf [--bf16]   (the MTP file alone)\n"
            "  DIR holds config.json, generation_config.json, model.safetensors.index.json, the\n"
            "  shards and tokenizer-compat/. --engram writes the engram as shard 2 of a split\n"
            "  (TRUNK is then shard 1). Without --out only the MTP file is written (the\n"
            "  mtp.* tensors and its copies of the trunk's token embedding and output). Prints\n"
            "  the sha256 of every file written.\n", prog, prog);
    return 2;
}

int main(int argc, char **argv) {
    pn_q4conv_opts o = { .mode = PN_Q4CONV_Q8_0 };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            o.model_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
            o.out_trunk = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)
            o.out_engram = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc)
            o.out_mtp = argv[++i];
        else if (strcmp(argv[i], "--bf16") == 0)
            o.mode = PN_Q4CONV_BF16;
        else if (strcmp(argv[i], "--metadata-only") == 0)
            o.metadata_only = 1;
        else
            return usage(argv[0]);
    }
    if (!o.model_dir || (!o.out_trunk && (!o.out_mtp || o.out_engram || o.metadata_only)))
        return usage(argv[0]);
    return pn_qwen4exp_convert(&o) == 0 ? 0 : 1;
}
