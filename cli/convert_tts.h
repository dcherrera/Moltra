/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   convert_tts.h
 * @brief  Narration-model subcommands of moltra-convert.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_CLI_CONVERT_TTS_H
#define PN_CLI_CONVERT_TTS_H

/** Run a TTS subcommand (argv[1] names it); -1 when argv[1] is not one of them. */
int pn_convert_tts_main(int argc, char **argv);

#endif
