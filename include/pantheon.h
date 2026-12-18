/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* The old name of the public header; it keeps working. Include moltra.h.
 * The engine's own sources still include this name; the Makefile passes
 * -DMOLTRA_IN_TREE so the note is only for programs built outside the tree. */
#ifndef MOLTRA_IN_TREE
#pragma message("pantheon.h is now moltra.h; this name keeps working")
#endif
#include "moltra.h"
