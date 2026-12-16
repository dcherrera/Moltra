/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_dump.h
 * @brief  Reader for llama.cpp graph dumps (index.tsv + data.bin + logits.bin) of the tiny
 *         qwen4exp model, written by the oracle's tiny_dump (tests only).
 */
#ifndef PN_TEST_QWEN4EXP_DUMP_H
#define PN_TEST_QWEN4EXP_DUMP_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[96];
    long ne[4];
    long offset;
    long nbytes;
} dump_entry;

typedef struct {
    dump_entry *e;
    int n;
    float *data;
    float *logits;
    long n_logits;
} dump_set;

static inline float *dump_read_file(const char *path, long *n_floats) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t)sz + 4);
    if (p && fread(p, 1, (size_t)sz, f) != (size_t)sz) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *n_floats = sz / 4;
    return p;
}

/* 0, or -1 when dir/index.tsv, data.bin or logits.bin cannot be read. */
static inline int dump_open(dump_set *d, const char *dir) {
    char path[600], line[512];
    memset(d, 0, sizeof(*d));
    snprintf(path, sizeof(path), "%s/index.tsv", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int cap = 0;
    while (fgets(line, sizeof(line), f)) {
        if (d->n == cap) {
            cap = cap ? cap * 2 : 1024;
            d->e = realloc(d->e, (size_t)cap * sizeof(*d->e));
        }
        dump_entry *e = &d->e[d->n];
        char *tab = strchr(line, '\t');
        char *tab2 = tab ? strchr(tab + 1, '\t') : NULL;
        if (!tab2)
            continue;
        size_t len = (size_t)(tab2 - tab - 1);
        if (len >= sizeof(e->name))
            len = sizeof(e->name) - 1;
        memcpy(e->name, tab + 1, len);
        e->name[len] = 0;
        if (sscanf(tab2 + 1, "%ld\t%ld\t%ld\t%ld\t%ld\t%ld", &e->ne[0], &e->ne[1], &e->ne[2],
                   &e->ne[3], &e->offset, &e->nbytes) == 6)
            d->n++;
    }
    fclose(f);
    long n = 0;
    snprintf(path, sizeof(path), "%s/data.bin", dir);
    d->data = dump_read_file(path, &n);
    snprintf(path, sizeof(path), "%s/logits.bin", dir);
    d->logits = dump_read_file(path, &d->n_logits);
    return d->data && d->logits ? 0 : -1;
}

/* The k-th (0-based) tensor named `name`, or NULL. */
static inline const dump_entry *dump_find(const dump_set *d, const char *name, int k) {
    for (int i = 0; i < d->n; i++)
        if (strcmp(d->e[i].name, name) == 0 && k-- == 0)
            return &d->e[i];
    return NULL;
}

static inline const float *dump_data(const dump_set *d, const dump_entry *e) {
    return d->data + e->offset / 4;
}

static inline void dump_close(dump_set *d) {
    free(d->e);
    free(d->data);
    free(d->logits);
    memset(d, 0, sizeof(*d));
}

#endif /* PN_TEST_QWEN4EXP_DUMP_H */
