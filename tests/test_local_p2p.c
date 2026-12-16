/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_local_p2p.c — TensorSwarm Phase 7 gate on one machine: two real `pantheon local`
 * children with --p2p and a real `tswarm` (PN_TEST_TSWARM, else tswarm on PATH; skipped
 * when neither), a signed TEST ONLY catalog whose files carry a root
 * (tests/local/fixtures/catalog_p2p.json), local discovery on a test port, and the local
 * HTTP fixture as Hugging Face.
 *   - box A installs from HF (tswarm with HF as web seed; no peer yet) and then seeds;
 *   - box B with HF unreachable installs the model from A alone (every byte from peers);
 *   - box B with HF up installs with A and HF both offered (the split is printed: tswarm
 *     races web seeds and peers, no peers-first rule yet);
 *   - box B with P2P off installs through curl as before;
 *   - red arm: A stopped, B with HF unreachable cannot install (so B's success came from A);
 *   - a stopped box leaves no seeding child behind (its seeding port is free again).
 */

#include "local_test_support.h"
#include "local_fixture_httpd.h"

#include "../src/local/tswarm_runner.h"

#define DIR   "build/test_local/p2p"
#define REV   "0123456789abcdef0123456789abcdef01234567"
#define ID    "p2p-mini"
#define BIG   (9 * 1024 * 1024 + 123)

static int g_httpd_port, g_dead_port, g_lsd_port;
static char g_cat_url[1200], g_tswarm[1024];

/* byte i = i * 31 + salt * 7 (sha256 and root pinned in the catalog). */
static void make_blob(const char *name, int salt, int size)
{
    char path[512];
    snprintf(path, sizeof(path), DIR "/www/teamide/test-fixtures/resolve/" REV "/%s", name);
    FILE *f = fopen(path, "wb");
    for (int i = 0; f && i < size; i++)
        fputc((i * 31 + salt * 7) & 0xff, f);
    if (f)
        fclose(f);
}

typedef struct {
    const char *name;
    int         port, p2p_port;
    char        port_s[16], p2p_port_s[16], lsd_s[16], hf[64];
    char        state[256], store[256], log[256];
    pid_t       pid;
    const char *key;
} box;

static int start_box(box *b, const char *name, int salt, int hf_port, bool p2p)
{
    memset(b, 0, sizeof(*b));
    b->name = name;
    b->port = lt_pick_port(salt);
    b->p2p_port = lt_pick_port(salt + 50);
    snprintf(b->port_s, sizeof(b->port_s), "%d", b->port);
    snprintf(b->p2p_port_s, sizeof(b->p2p_port_s), "%d", b->p2p_port);
    snprintf(b->lsd_s, sizeof(b->lsd_s), "%d", g_lsd_port);
    snprintf(b->hf, sizeof(b->hf), "http://127.0.0.1:%d", hf_port);
    snprintf(b->state, sizeof(b->state), DIR "/%s/state", name);
    snprintf(b->store, sizeof(b->store), DIR "/%s/store", name);
    snprintf(b->log, sizeof(b->log), DIR "/%s/serve.log", name);
    lt_make_dir(b->store);
    char *argv[32] = { "local", "--host", "127.0.0.1", "--port", b->port_s, "--state-dir",
                       b->state, "--store", b->store, "--no-mdns", "--allow-http",
                       "--catalog-url", g_cat_url, "--hf-base-url", b->hf };
    int n = 15;
    if (p2p) {
        argv[n++] = "--p2p";
        argv[n++] = "--tswarm";
        argv[n++] = g_tswarm;
        argv[n++] = "--p2p-port";
        argv[n++] = b->p2p_port_s;
        argv[n++] = "--p2p-lsd-port";
        argv[n++] = b->lsd_s;
    }
    argv[n] = NULL;
    b->pid = lt_spawn_local(n, argv, b->port, b->log);
    b->key = b->pid > 0 ? lt_admin_key(b->port, b->state) : NULL;
    static char keys[8][128];
    static int nk;
    if (b->key) {   /* lt_admin_key returns a static buffer: keep a copy per box */
        snprintf(keys[nk % 8], sizeof(keys[0]), "%s", b->key);
        b->key = keys[nk++ % 8];
    }
    return b->key ? 0 : -1;
}

static void stop_box(box *b)
{
    lt_stop(b->pid);
    b->pid = 0;
}

static int wait_body(box *b, const char *path, const char *needle, int seconds)
{
    for (int i = 0; i < seconds * 10; i++) {
        char *body = NULL;
        lt_http(b->port, "GET", path, b->key, NULL, &body);
        int hit = body && strstr(body, needle);
        free(body);
        if (hit)
            return 1;
        usleep(100000);
    }
    return 0;
}

/* Install the model; 1 = done, 0 = failed or timed out. */
static int install(box *b)
{
    char *body = NULL;

    if (!wait_body(b, "/local/catalog", "\"version\":1", 20))
        return 0;
    if (lt_http(b->port, "POST", "/local/models/install", b->key, "{\"catalog_id\":\"" ID "\"}",
                NULL) != 202)
        return 0;
    for (int i = 0; i < 1200; i++) {
        lt_http(b->port, "GET", "/local/models/install/" ID, b->key, NULL, &body);
        int done = body && strstr(body, "\"state\":\"done\"");
        int failed = body && strstr(body, "\"state\":\"failed\"");
        free(body);
        body = NULL;
        if (done || failed)
            return done;
        usleep(100000);
    }
    return 0;
}

/* Bytes from peers / web seeds that box b's log reports for `file`; -1 when absent. */
static long long log_bytes(const box *b, const char *file, int from_peers)
{
    char line[1024], want[256];
    long long peers = -1, web = -1;
    FILE *f = fopen(b->log, "r");

    snprintf(want, sizeof(want), "local: %s: tensorswarm: ", file);
    while (f && fgets(line, sizeof(line), f)) {
        const char *p = strstr(line, want);
        if (p)
            sscanf(p + strlen(want), "%lld bytes from peers, %lld from web seeds", &peers, &web);
    }
    if (f)
        fclose(f);
    return from_peers ? peers : web;
}

static int log_has(const box *b, const char *needle)
{
    char line[1024];
    int hit = 0;
    FILE *f = fopen(b->log, "r");
    while (f && !hit && fgets(line, sizeof(line), f))
        hit = strstr(line, needle) != NULL;
    if (f)
        fclose(f);
    return hit;
}

static void run_gate(void)
{
    box a, b;

    printf("seeder_box_installs_from_hf:\n");
    CHECK(start_box(&a, "a", 11, g_httpd_port, true) == 0, "box A up and paired");
    CHECK(install(&a), "A installed the model");
    CHECK(log_bytes(&a, "p2p-mini.gguf", 0) == BIG, "A: weights from the HF web seed (no peer yet)");
    int seeding = 0;
    for (int i = 0; i < 200 && !seeding; i++, usleep(100000))
        seeding = log_has(&a, "seeding 2 installed file(s)") && lt_wait_port(a.p2p_port, 100) == 0;
    CHECK(seeding, "A seeds its 2 installed files on its P2P port");
    sleep(1);

    printf("lan_only_install:\n");
    CHECK(start_box(&b, "b1", 21, g_dead_port, true) == 0, "box B (HF unreachable) up");
    CHECK(install(&b), "B installed the model with HF down");
    CHECK(log_bytes(&b, "p2p-mini.gguf", 1) == BIG && log_bytes(&b, "p2p-mini.gguf", 0) == 0,
          "B: every weights byte from A");
    CHECK(log_bytes(&b, "p2p-mini.extra.json", 1) == 4096, "B: the extra from A too");
    int b_port = b.p2p_port;
    stop_box(&b);
    CHECK(lt_port_free(b_port), "B stopped: its seeding child is gone");

    printf("lan_plus_hf_install:\n");
    CHECK(start_box(&b, "b2", 31, g_httpd_port, true) == 0, "box B (HF up) up");
    CHECK(install(&b), "B installed the model");
    CHECK(log_bytes(&b, "p2p-mini.gguf", 1) + log_bytes(&b, "p2p-mini.gguf", 0) == BIG,
          "B: tswarm got the weights with A and HF both offered");
    printf("    from peers %lld, from HF %lld\n", log_bytes(&b, "p2p-mini.gguf", 1),
           log_bytes(&b, "p2p-mini.gguf", 0));
    stop_box(&b);

    printf("p2p_off_unchanged:\n");
    CHECK(start_box(&b, "b3", 41, g_httpd_port, false) == 0, "box B (P2P off) up");
    CHECK(install(&b), "B installed through curl");
    CHECK(log_bytes(&b, "p2p-mini.gguf", 1) == -1 && !log_has(&b, "P2P on"), "tswarm never ran");
    stop_box(&b);

    printf("red_no_peer_no_hf:\n");
    int a_port = a.p2p_port;
    stop_box(&a);
    CHECK(lt_port_free(a_port), "A stopped: its seeding child is gone");
    CHECK(start_box(&b, "b4", 51, g_dead_port, true) == 0, "box B (HF unreachable) up");
    CHECK(!install(&b), "without A and HF the install fails");
    CHECK(log_has(&b, "falling back to HF"), "P2P failed, then the HF fallback failed");
    stop_box(&b);
}

int main(void)
{
    char cwd[1024];
    const char *env = getenv("PN_TEST_TSWARM");

    if (!getcwd(cwd, sizeof(cwd)))
        return 1;
    if (env && *env)
        snprintf(g_tswarm, sizeof(g_tswarm), "%s", env);
    else if (pn_tswarm_find(g_tswarm, sizeof(g_tswarm)) != 0) {
        printf("  [SKIP] no tswarm (set PN_TEST_TSWARM=/path/to/tswarm)\n");
        return lt_report("test_local_p2p");
    }
    if (access(g_tswarm, X_OK) != 0) {
        printf("  [SKIP] %s is not executable\n", g_tswarm);
        return lt_report("test_local_p2p");
    }
    setenv("PN_LOCAL_SEED_SCAN_MS", "200", 1);
    g_httpd_port = lt_pick_port(1);
    g_dead_port = lt_pick_port(2);    /* nothing listens here */
    g_lsd_port = 26000 + getpid() % 1000;
    snprintf(g_cat_url, sizeof(g_cat_url), "file://%s/tests/local/fixtures/catalog_p2p.json", cwd);
    lt_clean_dir(DIR);
    lt_make_dir(DIR "/www/teamide/test-fixtures/resolve/" REV);
    make_blob("p2p-mini.gguf", 5, BIG);
    make_blob("p2p-mini.extra.json", 6, 4096);

    fflush(stdout);
    pid_t httpd = fork();
    if (httpd == 0)
        _exit(fx_httpd_run(g_httpd_port, DIR "/www", 0, 0));
    lt_wait_port(g_httpd_port, 5000);
    run_gate();
    kill(httpd, SIGKILL);
    waitpid(httpd, NULL, 0);
    return lt_report("test_local_p2p");
}
