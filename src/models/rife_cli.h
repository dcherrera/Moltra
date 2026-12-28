/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_cli.h
 * @brief  `moltra interpolate` (rife_cli.c).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_CLI_H
#define PN_MODELS_RIFE_CLI_H

/** argv[0] is "interpolate". 0 on success, 1 on failure, 2 on a usage error. */
int pn_rife_cli_main(int argc, char **argv);

#endif /* PN_MODELS_RIFE_CLI_H */
