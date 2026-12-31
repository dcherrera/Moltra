/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_ingot.c
 * @brief  Coded GGUF: a .ingot of a GGUF opened as the GGUF, tensors decoded in place on acquire
 *         (see gguf_ingot.h).
 * @status Active
 * @issues None
 * @todo   None
 */
#include "gguf_ingot.h"
#include "gguf_dequant.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_hash.h"

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

/* The coded side of a pn_gguf_file (file->coded). */
typedef struct {
    ingot_reader *r;
    size_t *entry;      /* [n_tensors] the tensor's directory entry */
    uint8_t *held;      /* [n_tensors] 1 while its bytes are decoded in place */
    size_t page;
    pn_gguf_decode_fn decode;   /* NULL: the CPU decoder */
    void *decode_ctx;
    int lanes;                  /* decoder threads */
} coded_gguf;

static void coded_close(void *p) {
    coded_gguf *c = p;
    if (!c)
        return;
    ingot_reader_close(c->r);
    free(c->entry);
    free(c->held);
    free(c);
}

static ingot_reader *open_gguf_ingot(const char *path) {
    ingot_reader *r = NULL;
    if (ingot_reader_probe(path, NULL) != 1 || ingot_reader_open(path, &r) != 0)
        return NULL;
    if (ingot_reader_header(r)->kind != INGOT_SOURCE_GGUF) {
        ingot_reader_close(r);
        return NULL;
    }
    return r;
}

int pn_gguf_ingot_probe(const char *path) {
    const int rc = path ? ingot_reader_probe(path, NULL) : -1;
    if (rc != 1)
        return rc < 0 ? -1 : 0;
    ingot_reader *r = open_gguf_ingot(path);
    ingot_reader_close(r);
    return r ? 1 : 0;
}

/* Each tensor's entry: the named entry starting where the GGUF puts the tensor. */
static int map_entries(const pn_gguf_file *f, coded_gguf *c) {
    const uint64_t data_at = (uint64_t)((const uint8_t *)f->data - (const uint8_t *)f->mmap_base);
    const size_t n = ingot_reader_count(c->r);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &f->tensors[i];
        size_t k = 0;
        if (ingot_reader_find(c->r, t->name.data, &k) != 0 || k >= n) {
            fprintf(stderr, "gguf_ingot: tensor '%s' is not in the .ingot\n", t->name.data);
            return -1;
        }
        const ingot_entry *e = ingot_reader_entry(c->r, k);
        if (e->source_offset != data_at + t->offset ||
            e->source_offset + e->source_size > f->mmap_size) {
            fprintf(stderr, "gguf_ingot: tensor '%s' is at %llu in the .ingot, %llu in its GGUF "
                            "header\n", t->name.data, (unsigned long long)e->source_offset,
                    (unsigned long long)(data_at + t->offset));
            return -1;
        }
        c->entry[i] = k;
    }
    return 0;
}

pn_gguf_file *pn_gguf_open_any(const char *path) {
    ingot_reader *r = path ? open_gguf_ingot(path) : NULL;
    if (!r)
        return pn_gguf_open(path);
    uint64_t hsize = 0;
    const uint8_t *header = ingot_reader_source_header(r, &hsize);
    const uint64_t size = ingot_reader_source_size(r);
    const long sys_page = sysconf(_SC_PAGESIZE);
    const size_t page = sys_page > 0 ? (size_t)sys_page : 4096;
    if (!header || hsize == 0 || hsize > size) {
        fprintf(stderr, "gguf_ingot: %s holds no GGUF header\n", path);
        ingot_reader_close(r);
        return NULL;
    }
    /* The GGUF's layout, all PROT_NONE but the header: tensor bytes appear on acquire. */
    uint8_t *base = mmap(NULL, (size_t)size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                         -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "gguf_ingot: cannot reserve %llu bytes for %s\n", (unsigned long long)size,
                path);
        ingot_reader_close(r);
        return NULL;
    }
    const size_t hpages = ((size_t)hsize + page - 1) / page * page;
    if (mprotect(base, hpages, PROT_READ | PROT_WRITE) != 0) {
        munmap(base, (size_t)size);
        ingot_reader_close(r);
        return NULL;
    }
    memcpy(base, header, (size_t)hsize);
    pn_gguf_file *f = pn_gguf_open_mapped(base, (size_t)size, -1, path);
    coded_gguf *c = f ? calloc(1, sizeof(*c)) : NULL;
    if (!c) {
        pn_gguf_close(f);
        ingot_reader_close(r);
        return NULL;
    }
    c->r = r;
    c->page = page;
    f->coded = c;
    f->coded_close = coded_close;
    c->entry = calloc(f->n_tensors ? f->n_tensors : 1, sizeof(*c->entry));
    c->held = calloc(f->n_tensors ? f->n_tensors : 1, 1);
    if (!c->entry || !c->held || map_entries(f, c) != 0) {
        pn_gguf_close(f);
        return NULL;
    }
    fprintf(stderr, "gguf_ingot: %s is a coded GGUF (%llu tensors decoded at load)\n", path,
            (unsigned long long)f->n_tensors);
    return f;
}

bool pn_gguf_is_coded(const pn_gguf_file *file) {
    return file && file->coded;
}

const ingot_reader *pn_gguf_coded_reader(const pn_gguf_file *file) {
    const coded_gguf *c = file ? file->coded : NULL;
    return c ? c->r : NULL;
}

void pn_gguf_set_decoder(pn_gguf_file *file, pn_gguf_decode_fn fn, void *ctx, int lanes) {
    coded_gguf *c = file ? file->coded : NULL;
    if (!c)
        return;
    c->decode = fn;
    c->decode_ctx = ctx;
    c->lanes = fn ? (lanes < 1 ? 1 : lanes > PN_GGUF_MAX_LANES ? PN_GGUF_MAX_LANES : lanes) : 0;
}

static bool picked(pn_gguf_tensor_pick pick, void *ctx, const char *name) {
    return !pick || pick(name, ctx);
}

/* A plain GGUF's released tensors leave this process's memory: the file pages wholly inside each
 * (an edge page may hold a neighbour still in use) are dropped, out of the page cache as well, and
 * fault back from the file if read again (the mapping is private and read-only: the same bytes). */
#if defined(PN_GGUF_PLAIN_RED) && PN_GGUF_PLAIN_RED == 1
#define PLAIN_KEEP 1   /* red: the pages stay */
#else
#define PLAIN_KEEP 0
#endif
static void release_plain(pn_gguf_file *file, pn_gguf_tensor_pick pick, void *ctx) {
    const long sp = sysconf(_SC_PAGESIZE);
    const uintptr_t page = sp > 0 ? (uintptr_t)sp : 4096, data = (uintptr_t)file->data;
    if (PLAIN_KEEP || !file->data || file->overlay_base)   /* an overlay's tensors live in its own mapping */
        return;
    for (uint64_t i = 0; i < file->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &file->tensors[i];
        if (!picked(pick, ctx, t->name.data))
            continue;
        uint64_t numel = 1;
        for (uint32_t d = 0; d < t->n_dims && d < 4; d++)
            numel *= t->dims[d];
        const size_t bytes = pn_gguf_type_size(t->type, (size_t)numel);
        if (t->offset > file->data_size || bytes > file->data_size - t->offset)
            continue;
        const uintptr_t lo = (data + (uintptr_t)t->offset + page - 1) / page * page;
        const uintptr_t hi = (data + (uintptr_t)t->offset + bytes) / page * page;
        if (hi <= lo)
            continue;
#ifdef MADV_PAGEOUT
        madvise((void *)lo, (size_t)(hi - lo), MADV_PAGEOUT);
#endif
        madvise((void *)lo, (size_t)(hi - lo), MADV_DONTNEED);
    }
}

/* One acquire's tensors to decode (indices into file->tensors), shared by the lanes. */
typedef struct {
    const pn_gguf_file *file;
    coded_gguf *c;
    const uint64_t *todo;
    uint64_t n;
    uint8_t *cpu;            /* [n] 1: the decoder did not take it (the CPU decodes it after) */
    pthread_mutex_t mu;
    uint64_t next;           /* the next todo to claim */
    int failed;              /* a tensor failed: lanes stop claiming */
    uint64_t failed_tensor;
    int failed_rc;
} acquire_job;

typedef struct {
    acquire_job *j;
    int lane;
} lane_arg;

/* One lane: claim tensors until none is left, decode each with the set decoder, check its hash. */
static void *lane_run(void *p) {
    const lane_arg *a = p;
    acquire_job *j = a->j;
    coded_gguf *c = j->c;
    for (;;) {
        pthread_mutex_lock(&j->mu);
        const uint64_t t = j->failed ? j->n : j->next;
        j->next += t < j->n;
        pthread_mutex_unlock(&j->mu);
        if (t >= j->n)
            break;
        const uint64_t i = j->todo[t];
        const ingot_entry *e = ingot_reader_entry(c->r, c->entry[i]);
        uint8_t *dst = j->file->mmap_base + e->source_offset;
        uint64_t size = 0;
        const uint8_t *payload = ingot_reader_payload(c->r, c->entry[i], &size);
        int rc = payload ? c->decode(c->decode_ctx, a->lane, e, payload, size, dst) : -INGOT_EFORMAT;
        if (rc == -INGOT_EUNSUPPORTED) {
            j->cpu[t] = 1;
            continue;
        }
        if (!rc && ingot_hash64(dst, (size_t)e->source_size) != e->hash)
            rc = -INGOT_ECORRUPT;
        if (rc) {
            pthread_mutex_lock(&j->mu);
            if (!j->failed) {
                j->failed = 1;
                j->failed_tensor = i;
                j->failed_rc = rc;
            }
            pthread_mutex_unlock(&j->mu);
            break;
        }
        c->held[i] = 1;
    }
    return NULL;
}

/* The set decoder's lanes over the job (lane 0 on the caller's thread; a lane whose thread does
 * not start leaves its share to the others). */
static void run_lanes(acquire_job *j, int lanes) {
    pthread_t th[PN_GGUF_MAX_LANES];
    lane_arg arg[PN_GGUF_MAX_LANES];
    int started[PN_GGUF_MAX_LANES] = {0};
    for (int l = 0; l < lanes; l++)
        arg[l] = (lane_arg){j, l};
    for (int l = 1; l < lanes; l++)
        started[l] = pthread_create(&th[l], NULL, lane_run, &arg[l]) == 0;
    lane_run(&arg[0]);
    for (int l = 1; l < lanes; l++)
        if (started[l])
            pthread_join(th[l], NULL);
}

int pn_gguf_acquire(pn_gguf_file *file, pn_gguf_tensor_pick pick, void *ctx, int threads) {
    coded_gguf *c = file ? file->coded : NULL;
    if (!c)
        return file && file->lazy_acquire ? file->lazy_acquire(file->lazy, pick, ctx) : 0;
    if (threads <= 0) {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        threads = n > 0 ? (int)n : 1;
    }
    uint8_t *base = file->mmap_base;
    const uint64_t cap = file->n_tensors ? file->n_tensors : 1;
    uint64_t *todo = malloc(sizeof(*todo) * cap); /* the tensors to decode, in file order */
    uint8_t *cpu = calloc(cap, 1);
    size_t *index = malloc(sizeof(*index) * cap);
    uint8_t **out = malloc(sizeof(*out) * cap);
    int rc = todo && cpu && index && out ? 0 : -INGOT_ENOMEM;
    uint64_t n = 0;
    for (uint64_t i = 0; !rc && i < file->n_tensors; i++) {
        if (c->held[i] || !picked(pick, ctx, file->tensors[i].name.data))
            continue;
        const ingot_entry *e = ingot_reader_entry(c->r, c->entry[i]);
        if (e->source_size == 0) {
            c->held[i] = 1;
            continue;
        }
        const size_t lo = (size_t)e->source_offset / c->page * c->page;
        const size_t hi = (size_t)(e->source_offset + e->source_size + c->page - 1) / c->page * c->page;
        if (mprotect(base + lo, hi - lo, PROT_READ | PROT_WRITE) != 0) {
            fprintf(stderr, "gguf_ingot: tensor '%s' did not decode (%s)\n",
                    file->tensors[i].name.data, ingot_error_name(-INGOT_ENOMEM));
            rc = -INGOT_ENOMEM;
            break;
        }
        todo[n++] = i;
    }
    acquire_job j = {file, c, todo, n, cpu, PTHREAD_MUTEX_INITIALIZER, 0, 0, 0, 0};
    if (!rc && c->decode && n)
        run_lanes(&j, c->lanes);
    else if (!rc)
        memset(cpu, 1, n);
    if (!rc && j.failed) {
        fprintf(stderr, "gguf_ingot: tensor '%s' did not decode (%s)\n",
                file->tensors[j.failed_tensor].name.data, ingot_error_name(j.failed_rc));
        rc = j.failed_rc;
    }
    /* The CPU's share in one call (checks each hash): threads work across tensors as well as
     * inside them. todo is reused for the share's tensors. */
    size_t m = 0, failed = 0;
    for (uint64_t t = 0; !rc && t < n; t++) {
        if (!cpu[t])
            continue;
        const uint64_t i = todo[t];
        todo[m] = i;
        index[m] = c->entry[i];
        out[m++] = base + ingot_reader_entry(c->r, c->entry[i])->source_offset;
    }
    if (!rc && m) {
        rc = ingot_reader_decode_many(c->r, m, index, out, NULL, threads, &failed);
        if (rc)
            fprintf(stderr, "gguf_ingot: tensor '%s' did not decode (%s)\n",
                    failed < m ? file->tensors[todo[failed]].name.data : "?", ingot_error_name(rc));
    }
    for (size_t t = 0; !rc && t < m; t++)
        c->held[todo[t]] = 1;
    free(todo);
    free(cpu);
    free(index);
    free(out);
    return rc ? -1 : 0;
}

/* The coded payload of a released tensor leaves this process's memory: its file pages (read once to decode
 * it) are dropped, and fault back from the file if it is acquired again. Whole pages around it: a
 * neighbour's bytes on an edge page are clean file pages too, read again when touched. */
static void drop_payload(const coded_gguf *c, size_t entry) {
    uint64_t size = 0;
    const uint8_t *p = ingot_reader_payload(c->r, entry, &size);
    if (!p || size == 0)
        return;
    const uintptr_t lo = (uintptr_t)p / c->page * c->page;
    const uintptr_t hi = ((uintptr_t)p + (uintptr_t)size + c->page - 1) / c->page * c->page;
#ifdef MADV_PAGEOUT
    madvise((void *)lo, (size_t)(hi - lo), MADV_PAGEOUT);   /* out of the page cache as well */
#endif
    madvise((void *)lo, (size_t)(hi - lo), MADV_DONTNEED);
}

void pn_gguf_release(pn_gguf_file *file, pn_gguf_tensor_pick pick, void *ctx) {
    coded_gguf *c = file ? file->coded : NULL;
    if (!c) {
        if (file)
            release_plain(file, pick, ctx);
        if (file && file->lazy_release)
            file->lazy_release(file->lazy, pick, ctx);
        return;
    }
    uint8_t *base = file->mmap_base;
    for (uint64_t i = 0; i < file->n_tensors; i++) {
        if (!c->held[i] || !picked(pick, ctx, file->tensors[i].name.data))
            continue;
        const ingot_entry *e = ingot_reader_entry(c->r, c->entry[i]);
        /* Only the pages wholly inside the tensor: an edge page may hold a neighbour's bytes. */
        const size_t lo = (size_t)(e->source_offset + c->page - 1) / c->page * c->page;
        const size_t hi = (size_t)(e->source_offset + e->source_size) / c->page * c->page;
        if (hi > lo)
            mmap(base + lo, hi - lo, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
#if !(defined(PN_GGUF_INGOT_RED) && PN_GGUF_INGOT_RED == 1)   /* red: the payload pages stay */
        drop_payload(c, c->entry[i]);
#endif
        c->held[i] = 0;
    }
}

const uint8_t *pn_gguf_coded_payload(const pn_gguf_file *file, const char *name,
                                     const ingot_entry **entry, uint64_t *size) {
    const coded_gguf *c = file ? file->coded : NULL;
    if (!c || !name)
        return NULL;
    for (uint64_t i = 0; i < file->n_tensors; i++)
        if (strcmp(file->tensors[i].name.data, name) == 0) {
            if (entry)
                *entry = ingot_reader_entry(c->r, c->entry[i]);
            uint64_t n = 0;
            const uint8_t *p = ingot_reader_payload(c->r, c->entry[i], &n);
            if (size)
                *size = n;
            return p;
        }
    return NULL;
}
