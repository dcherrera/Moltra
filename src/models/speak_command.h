/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speak_command.h
 * @brief  `moltra speak`: narrate text with a speech model into an audio file.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_SPEAK_COMMAND_H
#define PN_MODELS_SPEAK_COMMAND_H

/** argv[0] is "speak". Returns the process exit code. */
int pn_speak_main(int argc, char **argv);

#endif /* PN_MODELS_SPEAK_COMMAND_H */
