/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tswarm_seeder.c
 * @brief  Implementation of the seeding child supervisor (see tswarm_seeder.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "tswarm_seeder.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#include "model_store.h"

#define SEED_FIXED_ARGS 24
#define SEED_NICE       10

struct pn_tswarm_seeder {
    pthread_mutex_t lock;
    pthread_cond_t  wake;
    pthread_t       thread;
    bool            stop;
    pn_tswarm_cfg   cfg;
    char            store_dir[1024];
    pn_tswarm_catalog_fn catalog_fn;
    void           *catalog_ctx;
    int             scan_ms;
    pid_t           pid;                                    /* the child; 0 = none */
    char            serving[PN_TSWARM_SEED_MAX_FILES][1024]; /* what the child serves */
    int             n_serving;
    char            found[PN_TSWARM_SEED_MAX_FILES][1024];   /* the latest scan */
};

static int compare_paths(const void *a, const void *b)
{
    return strcmp(a, b);
}

int pn_tswarm_installed_files(const char *store_dir, const pn_catalog_manifest *catalog,
                              char (*paths)[1024], int cap)
{
    int n = 0;

    for (int i = 0; catalog && i < catalog->n_models; i++) {
        const pn_cat_model *m = &catalog->models[i];
        for (int j = 0; j < m->n_files && n < cap; j++) {
            const pn_cat_file *f = &m->files[j];
            if (f->ingot.present && f->ingot.keep)
                continue;
            if (pn_model_store_path(store_dir, m, f, paths[n], sizeof(paths[n])) == 0 &&
                pn_model_store_file_size(paths[n]) == f->size)
                n++;
        }
    }
    qsort(paths, (size_t)n, sizeof(paths[0]), compare_paths);
    int kept = 0;
    for (int i = 0; i < n; i++)
        if (kept == 0 || strcmp(paths[kept - 1], paths[i]) != 0)
            memmove(paths[kept++], paths[i], sizeof(paths[0]));
    return kept;
}

/* Start `tswarm seed` over the scanned files (s->found[0..n)); output to seed.log. */
static pid_t spawn_seed(pn_tswarm_seeder *s, int n)
{
    char port[12], lsd_port[12], log_path[1100];
    char **argv = calloc((size_t)(SEED_FIXED_ARGS + 2 * n + 1), sizeof(char *));
    int a = 0;

    if (!argv)
        return -1;
    argv[a++] = "tswarm";
    argv[a++] = "seed";
    argv[a++] = s->store_dir;
    for (int i = 0; i < n; i++) {
        argv[a++] = "--file";
        argv[a++] = s->found[i];
    }
    if (s->cfg.port > 0) {
        snprintf(port, sizeof(port), "%d", s->cfg.port);
        argv[a++] = "--listen";
        argv[a++] = port;
    }
    const struct { const char *flag; const char *value; } caps[] = {
        { "--max-upload-rate", s->cfg.max_upload_rate },
        { "--monthly-upload", s->cfg.monthly_upload },
        { "--seed-hours", s->cfg.seed_hours },
    };
    for (size_t i = 0; i < sizeof(caps) / sizeof(caps[0]); i++)
        if (caps[i].value[0]) {
            argv[a++] = (char *)caps[i].flag;
            argv[a++] = (char *)caps[i].value;
        }
    int cap = SEED_FIXED_ARGS + 2 * n + 1;
    pn_tswarm_discovery_args(&s->cfg, argv, &a, cap, lsd_port, sizeof(lsd_port));
    argv[a] = NULL;

    snprintf(log_path, sizeof(log_path), "%s/seed.log", s->cfg.state_dir);
    int log_fd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    int null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    pid_t pid = log_fd >= 0 && null_fd >= 0 ? fork() : -1;
    if (pid == 0) {
        /* Child: only async-signal-safe calls until execv. */
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGTERM);   /* never outlive the box */
#endif
        setpriority(PRIO_PROCESS, 0, SEED_NICE);   /* hashing must not slow the serve */
        dup2(null_fd, 0);
        dup2(log_fd, 1);
        dup2(log_fd, 2);
        execv(s->cfg.tswarm, argv);
        _exit(127);
    }
    if (log_fd >= 0)
        close(log_fd);
    if (null_fd >= 0)
        close(null_fd);
    free(argv);
    return pid;
}

/* End the child this seeder started (its saved PID only). */
static void stop_child(pn_tswarm_seeder *s)
{
    if (s->pid <= 0)
        return;
    kill(s->pid, SIGTERM);
    while (waitpid(s->pid, NULL, 0) < 0 && errno == EINTR) {}
    s->pid = 0;
    s->n_serving = 0;
}

/* One scan: restart the child when the installed set changed or the child died. */
static void scan_once(pn_tswarm_seeder *s)
{
    pn_catalog_manifest *cat = s->catalog_fn(s->catalog_ctx);
    int n = pn_tswarm_installed_files(s->store_dir, cat, s->found, PN_TSWARM_SEED_MAX_FILES);
    free(cat);

    if (s->pid > 0 && waitpid(s->pid, NULL, WNOHANG) == s->pid) {
        fprintf(stderr, "local: tswarm seed exited; restarting it\n");
        s->pid = 0;
        s->n_serving = 0;
    }
    bool same = s->pid > 0 && n == s->n_serving;
    for (int i = 0; same && i < n; i++)
        same = strcmp(s->found[i], s->serving[i]) == 0;
    if (same || (n == 0 && s->pid <= 0))
        return;
    stop_child(s);
    if (n == 0)
        return;
    s->pid = spawn_seed(s, n);
    if (s->pid <= 0) {
        fprintf(stderr, "local: cannot start tswarm seed\n");
        s->pid = 0;
        return;
    }
    memcpy(s->serving, s->found, (size_t)n * sizeof(s->found[0]));
    s->n_serving = n;
    fprintf(stderr, "local: seeding %d installed file(s) through tensorswarm (log %s/seed.log)\n",
            n, s->cfg.state_dir);
}

static void *seeder_main(void *arg)
{
    pn_tswarm_seeder *s = arg;

    pthread_mutex_lock(&s->lock);
    while (!s->stop) {
        pthread_mutex_unlock(&s->lock);
        scan_once(s);
        pthread_mutex_lock(&s->lock);
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += s->scan_ms / 1000;
        until.tv_nsec += (long)(s->scan_ms % 1000) * 1000000L;
        if (until.tv_nsec >= 1000000000L) {
            until.tv_sec++;
            until.tv_nsec -= 1000000000L;
        }
        while (!s->stop && pthread_cond_timedwait(&s->wake, &s->lock, &until) != ETIMEDOUT) {}
    }
    pthread_mutex_unlock(&s->lock);
    stop_child(s);
    return NULL;
}

pn_tswarm_seeder *pn_tswarm_seeder_start(const pn_tswarm_cfg *cfg, const char *store_dir,
                                         pn_tswarm_catalog_fn catalog_fn, void *ctx)
{
    if (!cfg->tswarm[0] || !cfg->seed || !catalog_fn)
        return NULL;
    pn_tswarm_seeder *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->cfg = *cfg;
    snprintf(s->store_dir, sizeof(s->store_dir), "%s", store_dir);
    s->catalog_fn = catalog_fn;
    s->catalog_ctx = ctx;
    const char *env = getenv("PN_LOCAL_SEED_SCAN_MS");
    s->scan_ms = env && atoi(env) > 0 ? atoi(env) : PN_TSWARM_SEED_SCAN_MS;
    pthread_mutex_init(&s->lock, NULL);
    pthread_cond_init(&s->wake, NULL);
    if (pthread_create(&s->thread, NULL, seeder_main, s) != 0) {
        pthread_cond_destroy(&s->wake);
        pthread_mutex_destroy(&s->lock);
        free(s);
        return NULL;
    }
    return s;
}

void pn_tswarm_seeder_stop(pn_tswarm_seeder *s)
{
    if (!s)
        return;
    pthread_mutex_lock(&s->lock);
    s->stop = true;
    pthread_cond_signal(&s->wake);
    pthread_mutex_unlock(&s->lock);
    pthread_join(s->thread, NULL);
    pthread_cond_destroy(&s->wake);
    pthread_mutex_destroy(&s->lock);
    free(s);
}
