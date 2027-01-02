/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_local_desktop.c
 * @brief  Moltra Local desktop mode in a child process: the socket is 0600; over it (curl --unix-socket)
 *         /local/hardware and /v1/models answer 200; POST /v1/frames/interpolations reaches its route; pairing,
 *         people, keys and hosts routes answer 404; SIGTERM
 *         stops it with exit 0 and the socket file is gone. The serving choice is kept in a file and read back.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/local/local_serving.h"

#define DIR "build/test_local_desktop"
#define SOCK DIR "/run/moltra.sock"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

/* HTTP status of METHOD PATH over the socket (curl), or -1. */
static int status_of(const char *method, const char *path)
{
    char cmd[512], out[16] = "";
    snprintf(cmd, sizeof(cmd), "curl -s -o /dev/null -w '%%{http_code}' --max-time 10 -X %s --unix-socket %s "
                               "http://localhost%s", method, SOCK, path);
    FILE *p = popen(cmd, "r");
    if (!p)
        return -1;
    if (!fgets(out, sizeof(out), p))
        out[0] = 0;
    pclose(p);
    return out[0] ? atoi(out) : -1;
}

/* The body of METHOD PATH (with JSON `data`, may be NULL) over the socket into out; its HTTP status, or -1. */
static int body_of(const char *method, const char *path, const char *data, char *out, size_t cap)
{
    char cmd[1024], tail[16];
    snprintf(cmd, sizeof(cmd), "curl -s -w '\\n%%{http_code}' --max-time 10 -X %s --unix-socket %s %s%s%s "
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

/* The serving choice kept across restarts (local_serving.h): written, read back, the unknown and empty skipped,
 * the file 0600, a missing file refused. In this process only: the child serve has its own. */
static void test_serving_kept(void)
{
    char id[64], b[512] = "";
    struct stat st;
    FILE *f = fopen(DIR "/serving_in.json", "w");
    if (f) {
        fputs("{\"transcription\":\"asr-a\",\"chat\":null,\"speak\":\"x\",\"embeddings\":\"\"}\n", f);
        fclose(f);
    }
    CHECK(pn_local_serving_restore(DIR "/serving_in.json") == 0);
    CHECK(pn_local_serving_chosen("transcription", id, sizeof(id)) == 0 && strcmp(id, "asr-a") == 0);
    CHECK(pn_local_serving_chosen("chat", id, sizeof(id)) == -1);
    CHECK(pn_local_serving_chosen("embeddings", id, sizeof(id)) == -1);
    CHECK(pn_local_serving_chosen("speak", id, sizeof(id)) == -1);
    CHECK(pn_local_serving_save(DIR "/serving_out.json") == 0);
    f = fopen(DIR "/serving_out.json", "r");
    size_t n = f ? fread(b, 1, sizeof(b) - 1, f) : 0;
    if (f)
        fclose(f);
    b[n] = '\0';
    CHECK(strstr(b, "\"transcription\":\"asr-a\"") && strstr(b, "\"chat\":null"));
    CHECK(stat(DIR "/serving_out.json", &st) == 0 && (st.st_mode & 0777) == 0600);
    CHECK(pn_local_serving_restore(DIR "/no_such.json") == -1);
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    mkdir(DIR "/run", 0700);
    pid_t child = fork();
    if (child < 0) {   /* never kill(-1) below: it signals every process the user owns */
        fprintf(stderr, "test_local_desktop: fork failed\n");
        return 1;
    }
    if (child == 0) {
        if (!freopen(DIR "/serve.log", "w", stderr))
            _exit(4);
        char err[256];
        pn_local_desktop_opts o = { SOCK, DIR "/store", "", "mac-cpu", 2000000000ull, 2 };   /* a 2 GB budget */
        _exit(pn_local_desktop_run(&o, err, sizeof(err)) == 0 ? 0 : 3);
    }
    struct stat st;
    int up = 0;
    for (int i = 0; i < 200 && !up; i++) {   /* up to 10 s for the listener */
        up = stat(SOCK, &st) == 0 && status_of("GET", "/local/hardware") == 200;
        if (!up)
            usleep(50000);
    }
    CHECK(up);
    CHECK(stat(SOCK, &st) == 0 && (st.st_mode & 0777) == 0600);
    CHECK(status_of("GET", "/v1/models") == 200);
    CHECK(status_of("POST", "/v1/frames/interpolations") == 400);   /* reaches the route: no multipart body */
    CHECK(status_of("GET", "/local/people") == 404);
    CHECK(status_of("GET", "/local/keys") == 404);
    CHECK(status_of("POST", "/local/pair") == 404);
    CHECK(status_of("GET", "/local/hosts") == 404);
    char b[8192];
    CHECK(body_of("GET", "/local/hardware", NULL, b, sizeof(b)) == 200 && strstr(b, "\"type\":\"mac-cpu\"") &&
          strstr(b, "\"mem_total\":2000000000"));   /* one mac-cpu unit holding the budget */
    CHECK(body_of("GET", "/local/models/serving", NULL, b, sizeof(b)) == 200 &&
          strstr(b, "\"transcription\":null") && strstr(b, "\"chat\":null"));
    CHECK(body_of("POST", "/local/models/serving", "{\"capability\":\"transcription\",\"catalog_id\":\"x\"}", b,
                  sizeof(b)) == 404 && strstr(b, "x is not loaded here with transcription"));
    CHECK(body_of("POST", "/local/models/serving", "{\"capability\":\"speak\"}", b, sizeof(b)) == 400);
    CHECK(body_of("POST", "/local/models/load/cancel", "{\"catalog_id\":\"x\"}", b, sizeof(b)) == 404 &&
          strstr(b, "no load of x is running"));
    kill(child, SIGTERM);
    int status = 0;
    for (int i = 0; i < 300 && waitpid(child, &status, WNOHANG) == 0; i++)
        usleep(50000);
    if (waitpid(child, &status, WNOHANG) == 0) {   /* still running: do not leave it behind */
        kill(child, SIGKILL);
        waitpid(child, &status, 0);
        CHECK(!"the desktop serve did not stop on SIGTERM");
    }
    if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0))
        fprintf(stderr, "child: exited %d code %d, signalled %d sig %d\n", WIFEXITED(status), WEXITSTATUS(status),
                WIFSIGNALED(status), WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(stat(SOCK, &st) != 0);
    test_serving_kept();
    if (failures) {
        fprintf(stderr, "test_local_desktop: %d failure(s) (log: " DIR "/serve.log)\n", failures);
        return 1;
    }
    printf("test_local_desktop: ok\n");
    return 0;
}
