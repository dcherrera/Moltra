/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_local_state_root.c — the default state root after the rename:
 * ~/.moltra, or ~/.pantheon when only that one exists, read in place. Each case
 * is a HOME under build/test_local/state_root/ (old only, new only, both,
 * neither, .pantheon a plain file), through pn_local_parse_args as the box runs
 * it; --state-dir / --store still win; a keys.json and loaded.json written under
 * ~/.pantheon are read where they are, byte for byte unchanged, and nothing is
 * created under ~/.moltra.
 */

#include "local_test_support.h"

#include "../src/local/key_store.h"
#include "../src/local/loaded_set.h"
#include "../src/local/local_command.h"
#include "../src/local/state_root.h"

#define DIR "build/test_local/state_root"

static pn_local_ctx g_c;

static int exists(const char *path)
{
    struct stat sb;
    return stat(path, &sb) == 0;
}

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = calloc(1, 1 << 16);
    if (buf && fread(buf, 1, (1 << 16) - 1, f) == 0 && ferror(f)) {
        free(buf);
        buf = NULL;   /* a read error is no file, not an empty one */
    }
    fclose(f);
    return buf;
}

/* Parse no flags (or the given ones) with HOME = home. */
static int parse(const char *home, int argc, char **argv)
{
    setenv("HOME", home, 1);
    return pn_local_parse_args(&g_c, argc, argv, 1);
}

static int dirs_are(const char *home, const char *root)
{
    char st[1200], mo[1200];
    snprintf(st, sizeof(st), "%s/%s/local", home, root);
    snprintf(mo, sizeof(mo), "%s/%s/models", home, root);
    return strcmp(g_c.state_dir, st) == 0 && strcmp(g_c.store_dir, mo) == 0;
}

int main(void)
{
    char *none[] = { "local", NULL };
    char root[1200];
    int old = -1;

    printf("state_root:\n");
    lt_clean_dir(DIR);
    lt_make_dir(DIR "/neither");
    lt_make_dir(DIR "/new/.moltra");
    lt_make_dir(DIR "/old/.pantheon/local");
    lt_make_dir(DIR "/both/.moltra");
    lt_make_dir(DIR "/both/.pantheon/local");
    lt_make_dir(DIR "/oldfile");
    FILE *f = fopen(DIR "/oldfile/.pantheon", "w");
    if (f) fclose(f);

    CHECK(parse(DIR "/neither", 1, none) == 0 && dirs_are(DIR "/neither", ".moltra"),
          "neither: ~/.moltra");
    CHECK(parse(DIR "/new", 1, none) == 0 && dirs_are(DIR "/new", ".moltra"), "new only: ~/.moltra");
    CHECK(parse(DIR "/old", 1, none) == 0 && dirs_are(DIR "/old", ".pantheon"),
          "old only: ~/.pantheon");
    CHECK(parse(DIR "/both", 1, none) == 0 && dirs_are(DIR "/both", ".moltra"), "both: ~/.moltra");
    CHECK(parse(DIR "/oldfile", 1, none) == 0 && dirs_are(DIR "/oldfile", ".moltra"),
          ".pantheon a plain file: ~/.moltra");

    CHECK(pn_local_state_root(DIR "/old", root, sizeof(root), &old) == 0 && old == 1,
          "old only: flagged as the old root");
    CHECK(pn_local_state_root(DIR "/both", root, sizeof(root), &old) == 0 && old == 0,
          "both: not flagged");
    CHECK(pn_local_state_root(DIR "/neither", root, 8, &old) == -1, "too long: -1");

    char *flags[] = { "local", "--state-dir", "/srv/s", "--store", "/srv/m", NULL };
    CHECK(parse(DIR "/old", 5, flags) == 0 && strcmp(g_c.state_dir, "/srv/s") == 0 &&
          strcmp(g_c.store_dir, "/srv/m") == 0, "--state-dir / --store win over the old root");
    char *one[] = { "local", "--state-dir", "/srv/s", NULL };
    CHECK(parse(DIR "/old", 3, one) == 0 && strcmp(g_c.store_dir, DIR "/old/.pantheon/models") == 0,
          "--state-dir alone: the store still follows the old root");

    /* State an install made before the rename, read in place. */
    char secret[PN_KEY_SECRET_MAX];
    pn_key_store *ks = pn_key_store_open(DIR "/old/.pantheon/local/keys.json");
    CHECK(ks && pn_key_store_mint_device(ks, "p00000001", NULL, "app", "app", secret, NULL) == 0,
          "old keys.json written");
    pn_key_store_close(ks);
    pn_loaded_entry e, out[4];
    memset(&e, 0, sizeof(e));
    snprintf(e.catalog_id, sizeof(e.catalog_id), "model-a");
    snprintf(e.profile_id, sizeof(e.profile_id), "cpu");
    snprintf(e.path, sizeof(e.path), "/store/model-a.gguf");
    pn_loaded_set *ls = pn_loaded_set_open(DIR "/old/.pantheon/local/loaded.json");
    CHECK(ls && pn_loaded_set_add(ls, &e) == 0, "old loaded.json written");
    pn_loaded_set_close(ls);
    char *keys_before = slurp(DIR "/old/.pantheon/local/keys.json");
    char *loaded_before = slurp(DIR "/old/.pantheon/local/loaded.json");

    CHECK(parse(DIR "/old", 1, none) == 0, "old only: parse");
    char path[1200];
    snprintf(path, sizeof(path), "%s/keys.json", g_c.state_dir);
    ks = pn_key_store_open(path);
    CHECK(ks && pn_key_store_verify(ks, secret, NULL) == 0, "old keys.json: the key still verifies");
    pn_key_store_close(ks);
    snprintf(path, sizeof(path), "%s/loaded.json", g_c.state_dir);
    ls = pn_loaded_set_open(path);
    CHECK(ls && pn_loaded_set_list(ls, out, 4) == 1 && strcmp(out[0].catalog_id, "model-a") == 0,
          "old loaded.json: the entry is there");
    pn_loaded_set_close(ls);
    char *keys_after = slurp(DIR "/old/.pantheon/local/keys.json");
    char *loaded_after = slurp(DIR "/old/.pantheon/local/loaded.json");
    CHECK(keys_before && keys_after && strcmp(keys_before, keys_after) == 0,
          "keys.json bytes unchanged");
    CHECK(loaded_before && loaded_after && strcmp(loaded_before, loaded_after) == 0,
          "loaded.json bytes unchanged");
    CHECK(!exists(DIR "/old/.moltra"), "nothing created under ~/.moltra");

    free(keys_before);
    free(keys_after);
    free(loaded_before);
    free(loaded_after);
    return lt_report("test_local_state_root");
}
