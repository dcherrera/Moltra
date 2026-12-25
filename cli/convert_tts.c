/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   convert_tts.c
 * @brief  moltra-convert subcommands for the narration models:
 *           moltra-convert kokoro <hf_dir> <misaki_dir> -o <out.gguf> [--revision R]
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "convert_tts.h"

#include <stdio.h>
#include <string.h>

#include "../src/convert/kokoro_convert.h"

static int kokoro_main(int argc, char **argv)
{
    const char *dirs[2] = { NULL, NULL }, *out = NULL, *revision = "";
    int n_dirs = 0;
    kokoro_convert_report rep;
    char err[512];

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
            out = argv[++i];
        else if (strcmp(argv[i], "--revision") == 0 && i + 1 < argc)
            revision = argv[++i];
        else if (argv[i][0] != '-' && n_dirs < 2)
            dirs[n_dirs++] = argv[i];
        else
            n_dirs = 99;
    }
    if (n_dirs != 2 || !out) {
        fprintf(stderr, "usage: %s kokoro <hf_dir> <misaki_dir> -o <out.gguf> [--revision R]\n", argv[0]);
        return 2;
    }
    if (pn_kokoro_convert(dirs[0], dirs[1], out, revision, &rep, err, sizeof(err)) != 0) {
        fprintf(stderr, "kokoro: %s\n", err);
        return 1;
    }
    printf("wrote %s: %d tensors (%d voices), %llu model values, %llu lexicon entries "
           "(%llu from case variants), %llu POS-table entries\n", out, rep.tensors, rep.voices,
           (unsigned long long)rep.params, (unsigned long long)rep.lexicon_entries,
           (unsigned long long)rep.lexicon_grown, (unsigned long long)rep.heteronyms);
    return 0;
}

int pn_convert_tts_main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "kokoro") == 0)
        return kokoro_main(argc, argv);
    return -1;
}
