/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   stderr_capture.h
 * @brief  Capture stderr into a file for a test, then read it back (no pipe: no size limit).
 */
#ifndef PN_TEST_STDERR_CAPTURE_H
#define PN_TEST_STDERR_CAPTURE_H

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

/* Redirect fd 2 to `path` (truncated). Returns the saved fd, or -1. */
static inline int stderr_capture_begin(const char *path) {
    fflush(stderr);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        return -1;
    int saved = dup(2);
    dup2(fd, 2);
    close(fd);
    return saved;
}

/* Restore fd 2 and read up to cap-1 bytes of what was captured into buf. */
static inline void stderr_capture_end(int saved, const char *path, char *buf, size_t cap) {
    fflush(stderr);
    if (saved >= 0) {
        dup2(saved, 2);
        close(saved);
    }
    buf[0] = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return;
    size_t n = fread(buf, 1, cap - 1, fp);
    buf[n] = 0;
    fclose(fp);
}

#endif /* PN_TEST_STDERR_CAPTURE_H */
