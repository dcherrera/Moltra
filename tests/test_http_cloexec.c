/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_http_cloexec.c
 * @brief  The serve's listening sockets (TCP and unix) and accepted connections are close-on-exec, so a child
 *         the server starts (curl for a download, a seeder) never holds them: a dead server's socket must refuse
 *         connections, not accept them into a child that never answers.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "../src/serve/http_server.h"

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

static int cloexec(int fd)
{
    int f = fcntl(fd, F_GETFD);
    return f >= 0 && (f & FD_CLOEXEC);
}

int main(void)
{
    int tcp = hs_listen("127.0.0.1", 0);
    CHECK(tcp >= 0 && cloexec(tcp));
    const char *path = "tests/scratch_http_cloexec.sock";
    int ux = hs_listen_unix(path);
    CHECK(ux >= 0 && cloexec(ux));
    int c = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a;
    memset(&a, 0, sizeof(a));
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof(a.sun_path), "%s", path);
    CHECK(c >= 0 && connect(c, (struct sockaddr *)&a, sizeof(a)) == 0);
    int s = ux >= 0 ? hs_accept(ux) : -1;
    CHECK(s >= 0 && cloexec(s));
    if (s >= 0)
        close(s);
    if (c >= 0)
        close(c);
    if (ux >= 0)
        close(ux);
    if (tcp >= 0)
        close(tcp);
    unlink(path);
    if (failures)
        return 1;
    printf("test_http_cloexec: ok\n");
    return 0;
}
