/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * pn_env (src/core/pn_env.h): MOLTRA_<name> first, PANTHEON_<name> as the fallback with one
 * stderr note per name, NULL when neither is set. An old install that exports only the
 * PANTHEON_ names must behave exactly as before.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/core/pn_env.h"

static int g_failed = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stdout, "FAIL: %s\n", m); g_failed++; } \
                         else fprintf(stdout, "ok   %s\n", m); } while (0)

/* stderr goes to a pipe so the notes can be counted; each check writes a newline first so the
 * read never blocks. */
static int g_pipe[2];
static int notes(void)
{
    fflush(stderr);
    char buf[4096];
    ssize_t n = read(g_pipe[0], buf, sizeof buf - 1);
    if (n <= 0) return 0;
    buf[n] = 0;
    int k = 0;
    for (const char *p = buf; (p = strstr(p, "note: PANTHEON_")); p++) k++;
    return k;
}

static int same(const char *a, const char *b) { return a && b && strcmp(a, b) == 0; }

int main(void)
{
    if (pipe(g_pipe) != 0) return 1;
    int saved = dup(2);
    dup2(g_pipe[1], 2);
    unsetenv("MOLTRA_T_A"); unsetenv("PANTHEON_T_A");
    CHECK(pn_env("T_A") == NULL, "neither set: NULL");

    setenv("PANTHEON_T_A", "old", 1);
    CHECK(same(pn_env("T_A"), "old"), "only PANTHEON_T_A: its value");
    fprintf(stderr, "\n");
    CHECK(notes() == 1, "only PANTHEON_T_A: one note");
    CHECK(same(pn_env("T_A"), "old"), "PANTHEON_T_A again: its value");
    fprintf(stderr, "\n");
    CHECK(notes() == 0, "PANTHEON_T_A again: no second note");

    setenv("MOLTRA_T_A", "new", 1);
    CHECK(same(pn_env("T_A"), "new"), "both set: MOLTRA_T_A wins");

    unsetenv("PANTHEON_T_A");
    CHECK(same(pn_env("T_A"), "new"), "only MOLTRA_T_A: its value");

    setenv("MOLTRA_T_B", "", 1); setenv("PANTHEON_T_B", "1", 1);
    CHECK(same(pn_env("T_B"), ""), "MOLTRA_T_B set but empty: still wins");
    fprintf(stderr, "\n");
    CHECK(notes() == 0, "new names: no note");

    dup2(saved, 2);
    printf("test_pn_env: %s\n", g_failed ? "FAILED" : "passed");
    return g_failed ? 1 : 0;
}
