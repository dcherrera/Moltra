/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tswarm_runner.c
 * @brief  Implementation of the `tswarm get` child (see tswarm_runner.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "tswarm_runner.h"

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#define TSWARM_MAX_ARGS 40
#define LINE_MAX_BYTES  512

int pn_tswarm_find(char *out, size_t cap)
{
    const char *path = getenv("PATH");
    char dir[512];

    if (!path || !*path)
        path = "/usr/bin:/bin:/usr/local/bin";
    while (*path) {
        size_t n = strcspn(path, ":");
        if (n > 0 && n < sizeof(dir)) {
            struct stat sb;
            memcpy(dir, path, n);
            dir[n] = '\0';
            if (snprintf(out, cap, "%s/tswarm", dir) < (int)cap && stat(out, &sb) == 0 &&
                S_ISREG(sb.st_mode) && access(out, X_OK) == 0)
                return 0;
        }
        path += n + (path[n] == ':');
    }
    if (cap)
        out[0] = '\0';
    return -1;
}

bool pn_tswarm_cap_valid(const char *value)
{
    size_t n = strlen(value);

    return n > 0 && n < PN_TSWARM_CAP_MAX && strspn(value, "0123456789.KMGkmg-") == n;
}

int pn_tswarm_discovery_args(const pn_tswarm_cfg *cfg, char **argv, int *n, int cap,
                             char *lsd_port_buf, size_t lsd_port_cap)
{
    if (*n + 6 >= cap)
        return -1;
    argv[(*n)++] = "--state-dir";
    argv[(*n)++] = (char *)cfg->state_dir;
    if (!cfg->public_dht)
        argv[(*n)++] = "--no-dht";
    if (cfg->lsd_port > 0) {
        snprintf(lsd_port_buf, lsd_port_cap, "%d", cfg->lsd_port);
        argv[(*n)++] = "--lsd-port";
        argv[(*n)++] = lsd_port_buf;
    }
    return 0;
}

/* One line of the child's stdout: progress or the final report. */
static void parse_stdout_line(const char *line, pn_tswarm_progress_fn on_progress, void *user,
                              pn_tswarm_report *report)
{
    unsigned long long a = 0, b = 0;

    if (sscanf(line, "progress %llu %llu", &a, &b) == 2) {
        if (on_progress)
            on_progress(user, a);
    } else if (sscanf(line, "verified: %llu bytes from peers, %llu from web seeds", &a, &b) == 2) {
        report->from_peers = a;
        report->from_web = b;
    }
}

/* Line splitter over one pipe; an over-long line is cut at LINE_MAX_BYTES. */
typedef struct {
    int    fd;
    char   buf[LINE_MAX_BYTES];
    size_t len;
} line_reader;

/* Read what is ready; call fn on each whole line. @return 0, or -1 at EOF. */
static int read_lines(line_reader *r, void (*fn)(void *ctx, const char *line), void *ctx)
{
    char chunk[4096];
    ssize_t got = read(r->fd, chunk, sizeof(chunk));

    if (got < 0 && errno == EINTR)
        return 0;
    if (got <= 0)
        return -1;
    for (ssize_t i = 0; i < got; i++) {
        if (chunk[i] != '\n' && r->len < sizeof(r->buf) - 1) {
            r->buf[r->len++] = chunk[i];
            continue;
        }
        if (chunk[i] != '\n')
            continue;   /* over-long: drop the rest of the line */
        r->buf[r->len] = '\0';
        fn(ctx, r->buf);
        r->len = 0;
    }
    return 0;
}

typedef struct {
    pn_tswarm_progress_fn on_progress;
    void                 *user;
    pn_tswarm_report     *report;
    char                  last_err[256];
} child_ctx;

static void on_stdout_line(void *ctx, const char *line)
{
    child_ctx *c = ctx;
    parse_stdout_line(line, c->on_progress, c->user, c->report);
}

/* The child's last stderr line names why it failed. */
static void on_stderr_line(void *ctx, const char *line)
{
    child_ctx *c = ctx;
    if (line[0])
        snprintf(c->last_err, sizeof(c->last_err), "%.255s", line);
}

/* Fork + exec argv with stdout and stderr on pipes; read both until EOF, reap.
 * @return the exit code, or -1 */
static int run_child(const char *bin, char **argv, child_ctx *c)
{
    int out[2], errp[2];

    if (pipe(out) != 0)
        return -1;
    if (pipe(errp) != 0) {
        close(out[0]);
        close(out[1]);
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(out[0]);
        close(out[1]);
        close(errp[0]);
        close(errp[1]);
        return -1;
    }
    if (pid == 0) {
        /* Child: only async-signal-safe calls until execv. */
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGTERM);   /* die with the appliance */
#endif
        dup2(out[1], 1);
        dup2(errp[1], 2);
        close(out[0]);
        close(out[1]);
        close(errp[0]);
        close(errp[1]);
        execv(bin, argv);
        _exit(127);
    }
    close(out[1]);
    close(errp[1]);
    line_reader ro = { .fd = out[0] }, re = { .fd = errp[0] };
    bool open_o = true, open_e = true;
    while (open_o || open_e) {
        struct pollfd p[2];
        int np = 0, io = -1, ie = -1;
        if (open_o) {
            io = np;
            p[np++] = (struct pollfd){ .fd = out[0], .events = POLLIN };
        }
        if (open_e) {
            ie = np;
            p[np++] = (struct pollfd){ .fd = errp[0], .events = POLLIN };
        }
        if (poll(p, (nfds_t)np, -1) < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if (io >= 0 && (p[io].revents & (POLLIN | POLLHUP | POLLERR)))
            open_o = read_lines(&ro, on_stdout_line, c) == 0;
        if (ie >= 0 && (p[ie].revents & (POLLIN | POLLHUP | POLLERR)))
            open_e = read_lines(&re, on_stderr_line, c) == 0;
    }
    close(out[0]);
    close(errp[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int pn_tswarm_get(const pn_tswarm_cfg *cfg, const pn_cat_file *f, const char *web_url,
                  const char *protocols, const char *out_path, pn_tswarm_progress_fn on_progress,
                  void *user, pn_tswarm_report *report, char *err, size_t errlen)
{
    char size[24], lsd_port[12];
    char *argv[TSWARM_MAX_ARGS];
    int n = 0;
    pn_tswarm_report sink;

    if (!report)
        report = &sink;
    memset(report, 0, sizeof(*report));
    if (!cfg->tswarm[0] || !f->root[0]) {
        snprintf(err, errlen, "P2P off or no root for %s", f->filename);
        return -1;
    }
    snprintf(size, sizeof(size), "%" PRIu64, f->size);
    argv[n++] = "tswarm";
    argv[n++] = "get";
    argv[n++] = (char *)f->sha256;
    argv[n++] = "--size";
    argv[n++] = size;
    argv[n++] = "--root";
    argv[n++] = (char *)f->root;
    argv[n++] = "-o";
    argv[n++] = (char *)out_path;
    argv[n++] = "--progress";
    argv[n++] = "--no-seed";   /* the box seeds installed files itself (tswarm_seeder.h) */
    if (web_url) {
        argv[n++] = "--web";
        argv[n++] = (char *)web_url;
        argv[n++] = "--web-protocols";
        argv[n++] = (char *)protocols;
    }
    if (cfg->max_download_rate[0]) {
        argv[n++] = "--max-download-rate";
        argv[n++] = (char *)cfg->max_download_rate;
    }
    if (pn_tswarm_discovery_args(cfg, argv, &n, TSWARM_MAX_ARGS, lsd_port, sizeof(lsd_port)) != 0)
        return -1;
    argv[n] = NULL;

    child_ctx c = { on_progress, user, report, "" };
    int rc = run_child(cfg->tswarm, argv, &c);
    if (rc == 0)
        return 0;
    snprintf(err, errlen, "tswarm get %s (exit %d): %s", f->filename, rc,
             c.last_err[0] ? c.last_err : "no reason given");
    return -1;
}
