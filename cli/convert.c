/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * moltra-convert: convert checkpoints.
 *
 * Usage: moltra-convert <input.pth> -o <output.safetensors> [--inspect]
 *        moltra-convert qwen3-asr <hf_dir> <out.gguf> [...]   (Qwen3-ASR HF checkpoint -> BF16 GGUF)
 *        moltra-convert acestep <hf_dir> <out_dir> [...]     (ACE-Step 1.5 HF checkpoint -> four GGUFs)
 *        moltra-convert qwen3tts <hf_dir> <out.gguf> [...]    (Qwen3-TTS-12Hz HF checkpoint -> one GGUF)
 *        moltra-convert rife <flownet.pkl> <out.gguf>   (RIFE 4.25 torch checkpoint -> f32 GGUF)
 *        moltra-convert z-image <hf_dir> <out.gguf> [--repo R] [--revision REV] [--metadata-only]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pth/pth.h"
#include "safetensors/safetensors.h"

#include "../src/convert/acestep_convert.h"
#include "convert_tts.h"
#include "../src/convert/qwen3asr_convert.h"
#include "../src/convert/qwen3tts_convert.h"
#include "../src/convert/rife_convert.h"
#include "../src/convert/voicechat_convert.h"
#include "../src/convert/zimage_convert.h"

static void print_usage(const char *prog) {
    fprintf(stderr, "Usage: %s <input.pth> -o <output.safetensors> [--inspect]\n", prog);
    fprintf(stderr, "       %s kokoro <hf_dir> <misaki_dir> -o <out.gguf> [--revision R]\n", prog);
    fprintf(stderr, "       %s rife <flownet.pkl> <out.gguf>\n", prog);
    fprintf(stderr, "       %s z-image <hf_dir> <out.gguf> [--repo R] [--revision REV] [--metadata-only]\n",
            prog);
    fprintf(stderr, "       %s voicechat <model_dir> <llm_dir> <out.gguf> [--source R] [--llm-source R] [--metadata-only]\n",
            prog);
    fprintf(stderr, "\nOptions:\n");
    fprintf(stderr, "  --inspect   Print tensor table and exit (no conversion)\n");
}

/* moltra-convert z-image <hf_dir> <out.gguf> [--repo R] [--revision REV] [--metadata-only] */
static int convert_zimage(int argc, char **argv) {
    pn_zimconv_opts o = { 0 };
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--repo") == 0 && i + 1 < argc) {
            o.source_repo = argv[++i];
        } else if (strcmp(argv[i], "--revision") == 0 && i + 1 < argc) {
            o.source_revision = argv[++i];
        } else if (strcmp(argv[i], "--metadata-only") == 0) {
            o.metadata_only = 1;
        } else if (argv[i][0] != '-' && !o.hf_dir) {
            o.hf_dir = argv[i];
        } else if (argv[i][0] != '-' && !o.out_path) {
            o.out_path = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }
    if (!o.hf_dir || !o.out_path) {
        print_usage("moltra-convert");
        return 1;
    }
    return pn_zimage_convert(&o) == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "z-image") == 0)
        return convert_zimage(argc - 2, argv + 2);
    if (argc >= 2 && strcmp(argv[1], "rife") == 0)
        return pn_rife_convert_main(argc - 1, argv + 1);
    int tts_rc = pn_convert_tts_main(argc, argv);
    if (tts_rc >= 0)
        return tts_rc;
    if (argc >= 2 && strcmp(argv[1], "qwen3-asr") == 0)
        return pn_qwen3asr_convert_main(argc - 1, argv + 1);
    if (argc >= 2 && strcmp(argv[1], "acestep") == 0)
        return pn_acestep_convert_main(argc - 1, argv + 1);
    if (argc >= 2 && strcmp(argv[1], "qwen3tts") == 0)
        return pn_qwen3tts_convert_main(argc - 1, argv + 1);
    if (argc >= 2 && strcmp(argv[1], "voicechat") == 0)
        return pn_voicechat_convert_main(argc - 1, argv + 1);

    const char *input = NULL;
    const char *output = NULL;
    int inspect = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            output = argv[++i];
        } else if (strcmp(argv[i], "--inspect") == 0) {
            inspect = 1;
        } else if (argv[i][0] != '-') {
            input = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!input) {
        fprintf(stderr, "Error: no input file specified\n");
        print_usage(argv[0]);
        return 1;
    }

    if (!inspect && !output) {
        fprintf(stderr, "Error: no output file specified (use -o or --inspect)\n");
        print_usage(argv[0]);
        return 1;
    }

    /* Open .pth file */
    printf("Opening %s...\n", input);
    pt_file *pth = pt_open(input);
    if (!pth) {
        fprintf(stderr, "Error: failed to open %s\n", input);
        return 1;
    }

    int n = pt_tensor_count(pth);
    printf("Found %d tensors\n\n", n);

    /* Print tensor table */
    if (inspect || !output) {
        printf("%-50s %-8s %-20s %12s\n", "Name", "Dtype", "Shape", "Size");
        printf("%-50s %-8s %-20s %12s\n",
               "--------------------------------------------------",
               "--------", "--------------------", "------------");

        size_t total_bytes = 0;
        for (int i = 0; i < n; i++) {
            const pt_tensor *t = pt_tensor_at(pth, i);
            if (!t) continue;

            char shape_str[128] = {0};
            int off = 0;
            off += snprintf(shape_str + off, sizeof(shape_str) - off, "[");
            for (int d = 0; d < t->ndim; d++) {
                if (d > 0) off += snprintf(shape_str + off, sizeof(shape_str) - off, ", ");
                off += snprintf(shape_str + off, sizeof(shape_str) - off, "%lld",
                                (long long)t->shape[d]);
            }
            snprintf(shape_str + off, sizeof(shape_str) - off, "]");

            char size_str[32];
            if (t->data_size >= 1024 * 1024)
                snprintf(size_str, sizeof(size_str), "%.1f MB", (double)t->data_size / (1024 * 1024));
            else if (t->data_size >= 1024)
                snprintf(size_str, sizeof(size_str), "%.1f KB", (double)t->data_size / 1024);
            else
                snprintf(size_str, sizeof(size_str), "%zu B", t->data_size);

            printf("%-50s %-8s %-20s %12s\n",
                   t->name, fs_dtype_name(t->dtype), shape_str, size_str);

            total_bytes += t->data_size;
        }

        printf("\nTotal: %d tensors, %.1f MB\n", n, (double)total_bytes / (1024 * 1024));

        if (inspect) {
            pt_close(pth);
            return 0;
        }
    }

    /* Convert to safetensors */
    printf("Converting to %s...\n", output);

    fs_writer *w = fs_writer_new();
    if (!w) {
        fprintf(stderr, "Error: failed to create safetensors writer\n");
        pt_close(pth);
        return 1;
    }

    int skipped = 0;
    for (int i = 0; i < n; i++) {
        const pt_tensor *t = pt_tensor_at(pth, i);
        if (!t || !t->data || t->data_size == 0) {
            fprintf(stderr, "  Warning: skipping tensor '%s' (no data)\n", t ? t->name : "?");
            skipped++;
            continue;
        }
        fs_writer_add_tensor(w, t->name, t->dtype, t->shape, t->ndim, t->data);
    }

    if (!fs_writer_save(w, output)) {
        fprintf(stderr, "Error: failed to write %s\n", output);
        fs_writer_free(w);
        pt_close(pth);
        return 1;
    }

    fs_writer_free(w);
    pt_close(pth);

    printf("Done! Converted %d tensors (%d skipped)\n", n - skipped, skipped);
    return 0;
}
