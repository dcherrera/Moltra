/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_local_desktop_load.c
 * @brief  Moltra Local desktop mode with a real model, every request over the unix socket (curl --unix-socket),
 *         the signed TEST ONLY catalog (catalog_desktop.json, cached in the state folder), the model in the store:
 *   1. a 0.1 GB budget: the load is refused 507 "needs 0.6 GB, the Mac has 0.1 GB free" before anything loads
 *      (the serve never logs "local: loading"), and nothing is listed as loaded;
 *   2. a 4 GB budget: a cancel while the load runs (held open by this binary's PN_LOCAL_TEST_LOAD_HOLD) answers
 *      200, the load answers 409 "load of qwen3-0.6b-q8 cancelled", and nothing stays loaded;
 *   3. a load answers 200; its loaded row has capabilities ["chat"], mem_bytes > 0 and serving ["chat"];
 *      /local/models/serving names it for chat; a second model loads beside it (the mac-cpu unit is shared
 *      while models fit the budget); Serve switches chat to it; unloads free both and chat goes back to null;
 *   4. a 1 GB budget: a profile needing 900 GB is greyed out in the catalog and refused 507 for its memory
 *      (not "unit in use"); the second model is refused 507 while the first holds 0.64 GB;
 *   5. SIGTERM stops the serve with exit 0 and the socket file is gone.
 *         Uses models/qwen3-0.6b-Q8_0.gguf (PN_TEST_MODEL), skipped when absent. Run model loads on a Mac under
 *         foundry's metal/run_guarded.sh. The test signals only the serve child it forked.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "local_test_support.h"

#include "../include/moltra.h"

#define DIR   "build/test_local/desktop_load"
#define STORE DIR "/store"
#define SOCK  DIR "/run/moltra.sock"
#define HOLD  STORE "/state/load_hold"
#define ID    "qwen3-0.6b-q8"
#define ID_B  ID "-b"   /* a second catalog model (the same file) */
#define LOAD  "{\"catalog_id\":\"" ID "\",\"profile_id\":\"mac\"}"
#define LOAD_B "{\"catalog_id\":\"" ID_B "\",\"profile_id\":\"mac\"}"
#define ID_HUGE ID "-huge"   /* its profile needs 900 GB */

/* METHOD PATH (JSON `data`, may be NULL) over the socket; the body into out, the HTTP status, or -1. */
static int body_of(const char *method, const char *path, const char *data, char *out, size_t cap)
{
    char cmd[1024], tail[16];
    snprintf(cmd, sizeof(cmd), "curl -s -w '\\n%%{http_code}' --max-time 60 -X %s --unix-socket %s %s%s%s "
                               "http://localhost%s", method, SOCK, data ? "-H 'Content-Type: application/json' -d '" : "",
             data ? data : "", data ? "'" : "", path);
    FILE *p = popen(cmd, "r");
    size_t n = p ? fread(out, 1, cap - 1, p) : 0;
    if (p)
        pclose(p);
    out[n] = '\0';
    char *nl = strrchr(out, '\n');
    if (!nl)
        return -1;
    snprintf(tail, sizeof(tail), "%s", nl + 1);
    *nl = '\0';
    return atoi(tail);
}

/* Poll GET path until its body holds needle (or seconds run out). */
static int wait_for(const char *path, const char *needle, int seconds)
{
    char b[16384];
    for (int i = 0; i < seconds * 10; i++) {
        if (body_of("GET", path, NULL, b, sizeof(b)) == 200 && strstr(b, needle))
            return 1;
        usleep(100000);
    }
    return 0;
}

/* Fork the desktop serve with this budget; its stderr to log. The pid (> 0) once the catalog is in, else -1. */
static pid_t start_desktop(uint64_t budget, const char *log)
{
    pid_t child = fork();
    if (child < 0)
        return -1;
    if (child == 0) {
        if (!freopen(log, "w", stderr))
            _exit(4);
        setvbuf(stderr, NULL, _IONBF, 0);   /* the test reads the log while the serve runs */
        char err[256];
        pn_local_desktop_opts o = { SOCK, STORE, "", "mac-cpu", budget, 2 };
        _exit(pn_local_desktop_run(&o, err, sizeof(err)) == 0 ? 0 : 3);
    }
    if (!wait_for("/local/catalog", "\"version\":1", 20)) {
        kill(child, SIGKILL);
        waitpid(child, NULL, 0);
        return -1;
    }
    return child;
}

/* SIGTERM the serve (pid > 0, ours); 1 when it exits 0 within 15 s and its socket is gone. */
static int stop_desktop(pid_t child)
{
    int status = 0;
    struct stat st;
    if (child <= 0)
        return 0;
    kill(child, SIGTERM);
    for (int i = 0; i < 300 && waitpid(child, &status, WNOHANG) == 0; i++)
        usleep(50000);
    if (waitpid(child, &status, WNOHANG) == 0) {   /* still running: do not leave it behind */
        kill(child, SIGKILL);
        waitpid(child, &status, 0);
        return 0;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && stat(SOCK, &st) != 0;
}

/* cp src dst; 0 or -1. */
static int copy_file(const char *src, const char *dst)
{
    char b[65536];
    FILE *in = fopen(src, "rb"), *out = in ? fopen(dst, "wb") : NULL;
    size_t n, w = 0, r = 0;
    while (out && (n = fread(b, 1, sizeof(b), in)) > 0) {
        r += n;
        w += fwrite(b, 1, n, out);
    }
    if (in)
        fclose(in);
    if (out && fclose(out) != 0)
        return -1;
    return out && r > 0 && w == r ? 0 : -1;
}

/* 1 when the file holds needle. */
static int log_has(const char *path, const char *needle)
{
    char b[65536];
    FILE *f = fopen(path, "r");
    size_t n = f ? fread(b, 1, sizeof(b) - 1, f) : 0;
    if (f)
        fclose(f);
    b[n] = '\0';
    return strstr(b, needle) != NULL;
}

static void test_refused(void)
{
    char b[8192];
    printf("refused_before_loading:\n");
    pid_t pid = start_desktop(100000000ull, DIR "/serve1.log");
    CHECK(pid > 0, "desktop serve up with the catalog");
    int st = body_of("POST", "/local/models/load", LOAD, b, sizeof(b));
    CHECK(st == 507 && strstr(b, "needs 0.6 GB, the Mac has 0.1 GB free"), b);
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 && strstr(b, "\"models\":[]"),
          "nothing loaded");
    CHECK(body_of("GET", "/v1/models", NULL, b, sizeof(b)) == 200 && strstr(b, "\"data\":[]"), "nothing served");
    CHECK(stop_desktop(pid), "SIGTERM: exit 0, socket gone");
    CHECK(log_has(DIR "/serve1.log", "local: appliance ready") && !log_has(DIR "/serve1.log", "local: loading"),
          "the refused load never started loading");
}

/* POST the load in a curl child writing its body and status to files (no pipe: a pipe opened beside it could be
 * inherited by this long-running child and hold another request's read open). Its pid (> 0), or -1. */
static pid_t start_load(void)
{
    pid_t child = fork();
    if (child != 0)
        return child;
    if (!freopen(DIR "/load.status", "w", stdout))
        _exit(4);
    execlp("curl", "curl", "-s", "-o", DIR "/load.body", "-w", "%{http_code}", "--max-time", "60", "-X", "POST",
           "--unix-socket", SOCK, "-H", "Content-Type: application/json", "-d", LOAD,
           "http://localhost/local/models/load", (char *)NULL);
    _exit(5);
}

/* Wait for the load child (pid > 0, ours); its HTTP status, its body into out. */
static int finish_load(pid_t child, char *out, size_t cap)
{
    char s[16] = "";
    FILE *f;
    if (child <= 0)
        return -1;
    waitpid(child, NULL, 0);
    if ((f = fopen(DIR "/load.status", "r"))) {
        if (!fgets(s, sizeof(s), f))
            s[0] = '\0';
        fclose(f);
    }
    out[0] = '\0';
    if ((f = fopen(DIR "/load.body", "r"))) {
        out[fread(out, 1, cap - 1, f)] = '\0';
        fclose(f);
    }
    return s[0] ? atoi(s) : -1;
}

static void test_cancel_then_load(void)
{
    char b[16384], lb[8192];
    printf("cancel_then_load:\n");
    pid_t pid = start_desktop(4000000000ull, DIR "/serve2.log");
    CHECK(pid > 0, "desktop serve up with a 4 GB budget");
    FILE *h = fopen(HOLD, "w");
    if (h)
        fclose(h);
    CHECK(h != NULL, "load hold set");
    pid_t load = start_load();
    CHECK(load > 0, "load request sent");
    CHECK(wait_for("/local/models/loaded", "\"state\":\"loading\"", 20), "the load is running");
    CHECK(body_of("POST", "/local/models/load/cancel", "{\"catalog_id\":\"" ID "\"}", b, sizeof(b)) == 200 &&
          strstr(b, "\"cancelling\":\"" ID "\""), b);
    unlink(HOLD);
    CHECK(finish_load(load, lb, sizeof(lb)) == 409 && strstr(lb, "load of " ID " cancelled"), lb);
    CHECK(log_has(DIR "/serve2.log", "local: loading " ID), "the cancelled load had started");
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 && strstr(b, "\"models\":[]"),
          "nothing stays loaded after the cancel");
    CHECK(body_of("GET", "/v1/models", NULL, b, sizeof(b)) == 200 && strstr(b, "\"data\":[]"),
          "nothing served after the cancel");

    int st = body_of("POST", "/local/models/load", LOAD, b, sizeof(b));
    CHECK(st == 200, b);
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 &&
          strstr(b, "\"capabilities\":[\"chat\"]") && strstr(b, "\"serving\":[\"chat\"]") &&
          strstr(b, "\"mem_bytes\":") && !strstr(b, "\"mem_bytes\":0,"), b);
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 &&
          strstr(b, "\"chat\":\"" ID "\""), b);
    st = body_of("POST", "/local/models/load", LOAD_B, b, sizeof(b));
    CHECK(st == 200, b);   /* models share the mac-cpu unit while they fit the budget */
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 && strstr(b, "\"catalog_id\":\"" ID "\"") &&
          strstr(b, "\"catalog_id\":\"" ID_B "\""), b);
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 && strstr(b, "\"chat\":\"" ID "\""),
          "the first loaded model still serves chat");
    CHECK(body_of("POST", "/local/models/serving", "{\"capability\":\"chat\",\"catalog_id\":\"" ID_B "\"}", b,
                  sizeof(b)) == 200, b);
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 && strstr(b, "\"chat\":\"" ID_B "\""),
          b);
    CHECK(body_of("POST", "/admin/models/unload", "{\"name\":\"" ID_B "\"}", b, sizeof(b)) == 200, b);
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 && strstr(b, "\"chat\":\"" ID "\""),
          "its model unloaded: chat goes back to the one still loaded");
    CHECK(body_of("POST", "/admin/models/unload", "{\"name\":\"" ID "\"}", b, sizeof(b)) == 200, b);
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 && strstr(b, "\"models\":[]"),
          "unloaded");
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 && strstr(b, "\"chat\":null"), b);
    CHECK(stop_desktop(pid), "SIGTERM: exit 0, socket gone");
}

static void test_budget_shared(void)
{
    char b[8192];
    printf("second_model_past_the_budget:\n");
    pid_t pid = start_desktop(1000000000ull, DIR "/serve3.log");   /* 1 GB: one 0.64 GB model, not two */
    CHECK(pid > 0, "desktop serve up with a 1 GB budget");
    CHECK(body_of("GET", "/local/catalog", NULL, b, sizeof(b)) == 200 && strstr(b, "needs 900.0 GB, the Mac has "),
          "the catalog greys the 900 GB profile out for its memory");
    CHECK(body_of("POST", "/local/models/load", "{\"catalog_id\":\"" ID_HUGE "\",\"profile_id\":\"mac\"}", b,
                  sizeof(b)) == 507 && strstr(b, "needs 900.0 GB, the Mac has "), b);
    CHECK(body_of("POST", "/local/models/load", LOAD, b, sizeof(b)) == 200, b);
    int st = body_of("POST", "/local/models/load", LOAD_B, b, sizeof(b));
    CHECK(st == 507 && strstr(b, "needs 0.6 GB, the Mac has 0.") && strstr(b, " GB free"), b);
    CHECK(body_of("GET", "/local/models/loaded", NULL, b, sizeof(b)) == 200 && !strstr(b, ID_B), b);
    CHECK(body_of("POST", "/admin/models/unload", "{\"name\":\"" ID "\"}", b, sizeof(b)) == 200, b);
    CHECK(stop_desktop(pid), "SIGTERM: exit 0, socket gone");
}

int main(void)
{
    const char *model = getenv("PN_TEST_MODEL");
    char abs_model[1024];
    struct stat sb;

    if (!model || !*model)
        model = "models/qwen3-0.6b-Q8_0.gguf";
    if (stat(model, &sb) != 0 || !realpath(model, abs_model)) {
        printf("test_local_desktop_load: [SKIP] %s not found (set PN_TEST_MODEL)\n", model);
        return 0;
    }
    lt_clean_dir(DIR);
    lt_make_dir(DIR "/run");
    lt_make_dir(STORE "/state");
    chmod(DIR "/run", 0700);
    /* The catalog as a desktop that fetched it before keeps it (no fetch: desktop mode takes https only). */
    CHECK(copy_file("tests/local/fixtures/catalog_desktop.json", STORE "/state/catalog.json") == 0 &&
          copy_file("tests/local/fixtures/catalog_desktop.json.minisig", STORE "/state/catalog.json.minisig") == 0,
          "cached signed catalog");
    /* Installed: the store's name for the catalog file (id-sha12.gguf), linked to the model. */
    if (symlink(abs_model, STORE "/" ID "-9465e63a22ad.gguf") != 0 ||
        symlink(abs_model, STORE "/" ID_B "-9465e63a22ad.gguf") != 0 ||
        symlink(abs_model, STORE "/" ID_HUGE "-9465e63a22ad.gguf") != 0)
        perror("symlink");
    test_refused();
    test_cancel_then_load();
    test_budget_shared();
    return lt_report("test_local_desktop_load");
}
