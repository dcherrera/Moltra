/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_serve_pool.c
 * @brief  `moltra serve --model <speech model> --max-sessions N` gives the model a state for each live dictation
 *         (the registry's pool, mr_asr_pool_size) on the real startup path (pn_serve_main): the registry can only
 *         tell a transcriber once the audio backend is installed, so the backend must be in before the --model
 *         loads. Tiny Qwen3-ASR model on the CPU; --max-sessions 3 -> 3 states, none given -> no pool (the
 *         entry's one state, as before).
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proof: install the backend after the loads in serve_command.c (as it was): the 3-state check fails.
 * Child processes: at most 2, one at a time (a forked serve per case, pn_serve_main in this binary; never
 * re-executed); each is stopped by its saved pid (> 0). A child does not fork.
 */
#include "local_test_support.h"

#include <pthread.h>

#include "../src/serve/model_registry.h"
#include "../src/serve/serve_command.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_serve_pool"
#define OUT DIR "/states.txt"

/* In the serve child, once it listens: each loaded model's live-session states, to OUT. */
static int write_states(mr_registry *reg, const char *host, int port, void *user)
{
    (void)host;
    (void)port;
    (void)user;
    FILE *f = fopen(OUT ".part", "w");
    if (!f)
        return 0;
    pthread_mutex_lock(&reg->lock);
    for (int i = 0; i < MR_MAX_MODELS; i++)
        if (reg->entries[i].used)
            fprintf(f, "%d\n", reg->entries[i].n_asr_states);
    pthread_mutex_unlock(&reg->lock);
    fclose(f);
    rename(OUT ".part", OUT);
    return 0;
}

/* Serve the tiny model with argv's --max-sessions (NULL = none); the states it reported, or -1. */
static int states_with(const char *model, const char *max_sessions, int port)
{
    char port_s[16];
    snprintf(port_s, sizeof port_s, "%d", port);
    char *argv[] = { "serve", "--model", (char *)model, "--cpu", "--host", "127.0.0.1", "--port", port_s,
                     "--max-sessions", (char *)max_sessions, NULL };
    int argc = max_sessions ? 10 : 8;
    pn_serve_local_hooks hooks = { .on_listening = write_states };

    remove(OUT);
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        FILE *f = freopen(DIR "/serve.log", "a", stderr);
        (void)f;
        setvbuf(stderr, NULL, _IONBF, 0);
        setenv("ARGUS_TEST_CHILD", "1", 1);
        pn_serve_set_local_hooks(&hooks);
        _exit(pn_serve_main(argc, argv));
    }
    if (pid <= 0)
        return -1;
    int n = -1;
    for (int waited = 0; waited < 120000 && n < 0; waited += 100) {
        FILE *f = fopen(OUT, "r");
        if (f) {
            if (fscanf(f, "%d", &n) != 1)
                n = -1;
            fclose(f);
            break;
        }
        if (waitpid(pid, NULL, WNOHANG) == pid) {   /* the serve ended before it listened */
            pid = 0;
            break;
        }
        usleep(100000);
    }
    lt_stop(pid);
    return n;
}

int main(void)
{
    char model[256];
    if (getenv("ARGUS_TEST_CHILD"))
        return 0;   /* never runs nested */
    printf("test_asr_serve_pool\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    remove(DIR "/serve.log");
    snprintf(model, sizeof model, "%s/tiny-qwen3asr.gguf", DIR);
    CHECK(qwen3_asr_tiny_write(model) == 0, "the tiny Qwen3-ASR model is written");
    int port = 18000 + (int)(getpid() % 2000);
    while (!lt_port_free(port) && port < 21000)
        port++;

    int n3 = states_with(model, "3", port);
    printf("  --max-sessions 3: %d live-session states\n", n3);
    CHECK(n3 == 3, "--max-sessions 3: a state for each of 3 live dictations (backend in before the load)");
    int n1 = states_with(model, NULL, port);
    printf("  no --max-sessions: %d pool states\n", n1);
    CHECK(n1 == 0, "no --max-sessions: no pool, the entry's one state as before");
    return lt_report("test_asr_serve_pool");
}
