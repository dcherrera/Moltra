/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   catalog_check.c
 * @brief  build/tools/catalog_check: `moltra local check-catalog` without the engine, for
 *         tools/local/sign_catalog.sh and publish_catalog.sh (`make catalog-check` builds only
 *         the catalog parser and the signature check, in seconds).
 *
 *   build/tools/catalog_check <catalog.json> [<catalog.json.minisig>]
 *
 * Exit 0: the manifest parses with the box's own parser (and the signature verifies with
 * this build's keys); 1 refused; 2 usage.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include <stdio.h>

#include "../../src/local/catalog.h"

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: catalog_check <catalog.json> [<catalog.json.minisig>]\n");
        return 2;
    }
    return pn_catalog_check_files(argv[1], argc == 3 ? argv[2] : NULL, NULL, 0, stdout, stderr);
}
