/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_backend.h
 * @brief  The ACE-Step music backend the serve installs for POST /v1/audio/generations (oai_music_set_backend).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_BACKEND_H
#define PN_ACESTEP_BACKEND_H

#include "../serve/music_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The backend (static; makes music with PN_ARCH_ACESTEP models). */
const pn_music_backend *pn_acestep_music_backend(void);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_BACKEND_H */
