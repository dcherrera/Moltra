/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_local_p2p_unit.c — Pantheon Local TensorSwarm downloads against
 * a fake `tswarm` (tests/local/fake_tswarm.sh) and the local HTTP fixture:
 *   - catalog files[].root parses; a bad root refuses the manifest;
 *   - with P2P on and a root, the file comes from `tswarm get` (argument vector: sha256,
 *     size, root, -o <final>.tswarm, --no-seed, LAN only, the HF URL as web seed); progress
 *     lines reach on_bytes; nothing is fetched from HF;
 *   - a file whose .ingot moves fewer bytes asks peers only (no --web);
 *   - a failing child falls back to curl and leaves no .tswarm parts;
 *   - a child that returns wrong bytes with exit 0 is caught by the box's own sha256
 *     check, and curl installs the file;
 *   - no root, or P2P off: tswarm is never run;
 *   - the seeder serves exactly the installed catalog files, restarts on a new install and
 *     stops its child.
 */

#include "local_test_support.h"
#include "local_fixture_httpd.h"

#include <signal.h>

#include "../src/local/curl_runner.h"
#include "../src/local/downloader.h"
#include "../src/local/model_store.h"
#include "../src/local/sha256.h"
#include "../src/local/tswarm_runner.h"
#include "../src/local/tswarm_seeder.h"

#define DIR  "build/test_local/p2p_unit"
#define REV  "0123456789abcdef0123456789abcdef01234567"
#define BLOB (2 * 1024 * 1024 + 77)
#define ROOT "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"
#define ARGS DIR "/args.txt"

static char g_sha[65], g_sha_other[65], g_base[64];
static pn_tswarm_cfg g_p2p;

/* A deterministic file at www/<name> (and its sha256 in hex). */
static void make_blob(const char *name, unsigned salt, char *hex)
{
    char path[512];
    snprintf(path, sizeof(path), DIR "/www/teamide/test-fixtures/resolve/" REV "/%s", name);
    FILE *f = fopen(path, "wb");
    pn_sha256_ctx c;
    pn_sha256_init(&c);
    uint32_t x = salt;
    for (int i = 0; f && i < BLOB; i++) {
        x = x * 1103515245u + 12345u;
        uint8_t b = (uint8_t)(x >> 16);
        fputc(b, f);
        pn_sha256_update(&c, &b, 1);
    }
    if (f)
        fclose(f);
    uint8_t d[32];
    pn_sha256_final(&c, d);
    pn_hex_encode(d, 32, hex);
}

static void make_model(pn_cat_model *m, const char *id, const char *file, const char *sha,
                       const char *root)
{
    memset(m, 0, sizeof(*m));
    snprintf(m->id, sizeof(m->id), "%s", id);
    m->n_files = 1;
    pn_cat_file *f = &m->files[0];
    snprintf(f->role, sizeof(f->role), "weights");
    snprintf(f->hf_repo, sizeof(f->hf_repo), "teamide/test-fixtures");
    snprintf(f->revision, sizeof(f->revision), REV);
    snprintf(f->filename, sizeof(f->filename), "%s", file);
    snprintf(f->sha256, sizeof(f->sha256), "%s", sha);
    snprintf(f->root, sizeof(f->root), "%s", root);
    f->size = BLOB;
}

/* Whether the recorded argument vector holds `arg` (then `next`, when given). */
static int args_have(const char *arg, const char *next)
{
    char line[1200], prev[1200] = "";
    FILE *f = fopen(ARGS, "r");
    int hit = 0;

    while (f && !hit && fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\n")] = '\0';
        hit = next ? strcmp(prev, arg) == 0 && strcmp(line, next) == 0 : strcmp(line, arg) == 0;
        snprintf(prev, sizeof(prev), "%s", line);
    }
    if (f)
        fclose(f);
    return hit;
}

static int file_hashes_to(const char *path, const char *sha)
{
    uint8_t d[32];
    char hex[65];
    if (pn_sha256_file(path, d) != 0)
        return 0;
    pn_hex_encode(d, 32, hex);
    return strcmp(hex, sha) == 0;
}

static uint64_t g_max_bytes;
static int g_bytes_calls;

static void record_bytes(void *user, uint64_t bytes)
{
    (void)user;
    g_bytes_calls++;
    if (bytes > g_max_bytes)
        g_max_bytes = bytes;
}

static void set_mode(const char *mode, const char *src)
{
    setenv("FAKE_TSWARM_MODE", mode, 1);
    setenv("FAKE_TSWARM_SRC", src ? src : "", 1);
    unlink(ARGS);
}

static void test_catalog_root(void)
{
    static const char *head =
        "{\"schema\":1,\"version\":1,\"published\":\"2026-12-10\",\"models\":[{\"id\":\"m\","
        "\"name\":\"M\",\"licence\":{\"id\":\"apache-2.0\",\"url\":\"u\"},\"files\":[{"
        "\"role\":\"weights\",\"hf_repo\":\"teamide/x\",\"revision\":\"" REV "\","
        "\"filename\":\"m.gguf\",\"size\":10,\"sha256\":\"" ROOT "\"";
    static const char *tail =
        "}],\"profiles\":[{\"id\":\"cpu\",\"hardware\":{\"unit_type\":\"cpu\",\"count\":1},"
        "\"load\":{\"ctx_cap\":4096,\"max_sessions\":1},\"measured\":{\"decode_tok_s\":{\"8k\":1},"
        "\"ttft\":{\"prompt_tokens\":1,\"seconds\":1},\"context_window\":4096}}]}]}";
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char json[2048], err[256];

    printf("catalog_root:\n");
    snprintf(json, sizeof(json), "%s%s", head, tail);
    CHECK(pn_cat_manifest_parse(json, m, err, sizeof(err)) == 0 && m->models[0].files[0].root[0] == 0,
          "no root: parses, root empty");
    snprintf(json, sizeof(json), "%s,\"root\":\"" ROOT "\"%s", head, tail);
    CHECK(pn_cat_manifest_parse(json, m, err, sizeof(err)) == 0 &&
          strcmp(m->models[0].files[0].root, ROOT) == 0, "root parses");
    snprintf(json, sizeof(json), "%s,\"root\":\"%.63s\"%s", head, ROOT, tail);
    CHECK(pn_cat_manifest_parse(json, m, err, sizeof(err)) == -1 && strstr(err, "root"),
          "63-hex root refused");
    snprintf(json, sizeof(json), "%s,\"root\":\"%.63sG\"%s", head, ROOT, tail);
    CHECK(pn_cat_manifest_parse(json, m, err, sizeof(err)) == -1, "non-hex root refused");
    free(m);
}

static void test_p2p_ok(void)
{
    pn_cat_model m;
    char err[256], final[1024], url[1024], tsw[1100];

    printf("p2p_ok:\n");
    /* Not on the HF fixture: only tswarm can supply it. */
    make_model(&m, "p2p-only", "absent.gguf", g_sha, ROOT);
    pn_download_cfg cfg = { DIR "/store", g_base, PN_CURL_PROTOCOLS_ANY, NULL, &g_p2p, record_bytes };
    pn_model_store_path(cfg.store_dir, &m, &m.files[0], final, sizeof(final));
    snprintf(tsw, sizeof(tsw), "%s.tswarm", final);
    set_mode("ok", DIR "/www/teamide/test-fixtures/resolve/" REV "/a.gguf");
    g_max_bytes = 0;
    g_bytes_calls = 0;
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(file_hashes_to(final, g_sha), "installed with the catalog sha256");
    CHECK(args_have("get", NULL) && args_have("get", g_sha), "tswarm get <sha256>");
    char size[24];
    snprintf(size, sizeof(size), "%d", BLOB);
    CHECK(args_have("--size", size) && args_have("--root", ROOT), "size and root from the catalog");
    CHECK(args_have("-o", tsw), "-o <final>.tswarm (never the curl part file)");
    pn_cat_file_url(g_base, &m.files[0], url, sizeof(url));
    CHECK(args_have("--web", url) && args_have("--web-protocols", PN_CURL_PROTOCOLS_ANY),
          "HF resolve URL as web seed, with the box's protocols");
    CHECK(args_have("--no-seed", NULL) && args_have("--no-dht", NULL) &&
          args_have("--state-dir", g_p2p.state_dir) && args_have("--progress", NULL),
          "--no-seed, LAN only, state dir, progress");
    CHECK(g_bytes_calls >= 2 && g_max_bytes == BLOB, "progress lines reach on_bytes");
    CHECK(pn_model_store_file_size(tsw) == 0, "no .tswarm file left");
}

static void test_ingot_peers_only(void)
{
    pn_cat_model m;
    char err[256];

    printf("ingot_peers_only:\n");
    make_model(&m, "p2p-ingot", "b.gguf", g_sha_other, ROOT);
    pn_cat_ingot *g = &m.files[0].ingot;
    g->present = true;
    snprintf(g->hf_repo, sizeof(g->hf_repo), "teamide/test-fixtures");
    snprintf(g->revision, sizeof(g->revision), REV);
    snprintf(g->filename, sizeof(g->filename), "b.gguf.ingot");
    g->size = BLOB / 2;
    pn_download_cfg cfg = { DIR "/store", g_base, PN_CURL_PROTOCOLS_ANY, NULL, &g_p2p, NULL };
    set_mode("ok", DIR "/www/teamide/test-fixtures/resolve/" REV "/b.gguf");
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(args_have("get", g_sha_other) && !args_have("--web", NULL),
          "a smaller .ingot: tswarm asks peers only");
}

static void test_fallbacks(void)
{
    pn_cat_model m;
    char err[256], final[1024], tsw[1100], path[1200];

    printf("fallbacks:\n");
    pn_download_cfg cfg = { DIR "/store", g_base, PN_CURL_PROTOCOLS_ANY, NULL, &g_p2p, NULL };
    make_model(&m, "p2p-fail", "a.gguf", g_sha, ROOT);
    pn_model_store_path(cfg.store_dir, &m, &m.files[0], final, sizeof(final));
    snprintf(tsw, sizeof(tsw), "%s.tswarm", final);
    set_mode("fail", NULL);
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(args_have("get", NULL), "tswarm ran");
    CHECK(file_hashes_to(final, g_sha), "curl installed it after the child failed");
    snprintf(path, sizeof(path), "%s.part", tsw);
    CHECK(pn_model_store_file_size(path) == 0 && access(path, F_OK) != 0, "tswarm part dropped");
    snprintf(path, sizeof(path), "%s.part.state", tsw);
    CHECK(access(path, F_OK) != 0, "tswarm resume state dropped");

    make_model(&m, "p2p-lie", "a.gguf", g_sha, ROOT);
    pn_model_store_path(cfg.store_dir, &m, &m.files[0], final, sizeof(final));
    snprintf(tsw, sizeof(tsw), "%s.tswarm", final);
    set_mode("lie", DIR "/www/teamide/test-fixtures/resolve/" REV "/a.gguf");
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(args_have("get", NULL), "tswarm ran and claimed success");
    CHECK(file_hashes_to(final, g_sha), "its wrong bytes were refused; curl installed the file");
    CHECK(access(tsw, F_OK) != 0, "the wrong bytes are deleted");

    make_model(&m, "p2p-noroot", "a.gguf", g_sha, "");
    set_mode("ok", DIR "/www/teamide/test-fixtures/resolve/" REV "/a.gguf");
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(access(ARGS, F_OK) != 0, "no root: tswarm never runs");

    make_model(&m, "p2p-off", "a.gguf", g_sha, ROOT);
    cfg.p2p = NULL;
    CHECK(pn_download_file(&cfg, &m, &m.files[0], NULL, NULL, err, sizeof(err)) == 0, err);
    CHECK(access(ARGS, F_OK) != 0, "P2P off: tswarm never runs");
}

static int wait_pid_file(pid_t *pid, int ms)
{
    for (int i = 0; i < ms / 50; i++) {
        FILE *f = fopen(DIR "/seed.pid", "r");
        int got = f && fscanf(f, "%d", pid) == 1;
        if (f)
            fclose(f);
        if (got)
            return 1;
        usleep(50000);
    }
    return 0;
}

/* The seeder's catalog: a heap copy of the test's manifest (the seeder frees it). */
static pn_catalog_manifest *snapshot_of(void *ctx)
{
    pn_catalog_manifest *copy = malloc(sizeof(*copy));
    if (copy)
        *copy = *(const pn_catalog_manifest *)ctx;
    return copy;
}

static void test_seeder(void)
{
    pn_catalog_manifest *cat = calloc(1, sizeof(*cat));
    char (*paths)[1024] = calloc(8, sizeof(*paths));
    char err[256], p0[1024], p1[1024];
    const char *store = DIR "/seedstore";

    printf("seeder:\n");
    lt_make_dir(store);
    cat->n_models = 3;
    make_model(&cat->models[0], "seed-b", "b.gguf", g_sha_other, ROOT);
    make_model(&cat->models[1], "seed-a", "a.gguf", g_sha, "");
    make_model(&cat->models[2], "seed-kept", "k.gguf", g_sha, "");
    cat->models[2].files[0].ingot.present = cat->models[2].files[0].ingot.keep = true;
    CHECK(pn_tswarm_installed_files(store, cat, paths, 8) == 0, "nothing installed: no files");
    pn_download_cfg cfg = { store, g_base, PN_CURL_PROTOCOLS_ANY, NULL, NULL, NULL };
    CHECK(pn_download_file(&cfg, &cat->models[1], &cat->models[1].files[0], NULL, NULL, err,
                           sizeof(err)) == 0, err);
    pn_model_store_path(store, &cat->models[1], &cat->models[1].files[0], p0, sizeof(p0));
    CHECK(pn_tswarm_installed_files(store, cat, paths, 8) == 1 && strcmp(paths[0], p0) == 0,
          "one installed file listed (root not needed to seed; kept .ingot skipped)");

    pn_tswarm_cfg seed = g_p2p;
    seed.seed = true;
    seed.port = 47001;
    snprintf(seed.max_upload_rate, sizeof(seed.max_upload_rate), "2M");
    setenv("FAKE_TSWARM_PID", DIR "/seed.pid", 1);
    unlink(DIR "/seed.pid");
    set_mode("seed", NULL);
    setenv("PN_LOCAL_SEED_SCAN_MS", "100", 1);
    pn_tswarm_seeder *s = pn_tswarm_seeder_start(&seed, store, snapshot_of, cat);
    pid_t first = 0, second = 0;
    CHECK(s && wait_pid_file(&first, 5000), "seed child started");
    CHECK(args_have("seed", store) && args_have("--file", p0) && args_have("--listen", "47001") &&
          args_have("--max-upload-rate", "2M") && args_have("--no-dht", NULL),
          "tswarm seed <store> --file <installed> --listen, caps, LAN only");
    unlink(DIR "/seed.pid");
    CHECK(pn_download_file(&cfg, &cat->models[0], &cat->models[0].files[0], NULL, NULL, err,
                           sizeof(err)) == 0, err);
    pn_model_store_path(store, &cat->models[0], &cat->models[0].files[0], p1, sizeof(p1));
    CHECK(wait_pid_file(&second, 5000) && second != first, "a new install restarts the child");
    CHECK(args_have("--file", p0) && args_have("--file", p1), "both installed files served");
    CHECK(kill(first, 0) != 0, "the old child is gone");
    pn_tswarm_seeder_stop(s);
    CHECK(kill(second, 0) != 0, "stop ends the child");
    pn_tswarm_cfg off = seed;
    off.seed = false;
    CHECK(pn_tswarm_seeder_start(&off, store, snapshot_of, cat) == NULL, "--no-p2p-seed: no seeder");
    off = seed;
    off.tswarm[0] = '\0';
    CHECK(pn_tswarm_seeder_start(&off, store, snapshot_of, cat) == NULL, "P2P off: no seeder");
    free(paths);
    free(cat);
}

int main(void)
{
    int port = lt_pick_port(41);

    lt_clean_dir(DIR);
    lt_make_dir(DIR "/store");
    lt_make_dir(DIR "/www/teamide/test-fixtures/resolve/" REV);
    make_blob("a.gguf", 7, g_sha);
    make_blob("b.gguf", 9, g_sha_other);
    test_catalog_root();
    if (!pn_curl_path()) {
        printf("  [SKIP] curl not installed\n");
        return lt_report("test_local_p2p_unit");
    }
    memset(&g_p2p, 0, sizeof(g_p2p));
    char cwd[512];
    CHECK(getcwd(cwd, sizeof(cwd)) != NULL, "cwd");
    CHECK(snprintf(g_p2p.tswarm, sizeof(g_p2p.tswarm), "%s/tests/local/fake_tswarm.sh", cwd) <
              (int)sizeof(g_p2p.tswarm), "the fake tswarm path fits");
    CHECK(snprintf(g_p2p.state_dir, sizeof(g_p2p.state_dir), "%s/" DIR "/tswarm_state", cwd) <
              (int)sizeof(g_p2p.state_dir), "the state dir fits");
    lt_make_dir(DIR "/tswarm_state");
    setenv("FAKE_TSWARM_ARGS", ARGS, 1);
    snprintf(g_base, sizeof(g_base), "http://127.0.0.1:%d", port);
    fflush(stdout);
    pid_t httpd = fork();
    if (httpd == 0)
        _exit(fx_httpd_run(port, DIR "/www", 0, 0));
    lt_wait_port(port, 5000);
    test_p2p_ok();
    test_ingot_peers_only();
    test_fallbacks();
    test_seeder();
    kill(httpd, SIGKILL);
    waitpid(httpd, NULL, 0);
    return lt_report("test_local_p2p_unit");
}
