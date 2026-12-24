/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   torch_pickle.c
 * @brief  A pickle interpreter for torch.save output that builds plain values and never calls
 *         anything: GLOBAL resolves only the whitelisted names, REDUCE only rebuilds tensors and
 *         empty OrderedDicts, BINPERSID only makes storage references. Any other global or an
 *         opcode outside protocol 0-5's data subset refuses the file.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "torch_zip_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TZ_MAX_STACK 1000000

typedef struct {
    const uint8_t *p, *end;
    tz_heap *heap;
    tz_val **stack;
    size_t sp, stack_cap;
    tz_val **memo;
    size_t memo_cap;
    char *err;
    size_t err_cap;
    int failed;
} tz_vm;

static void fail(tz_vm *vm, const char *what, const char *detail)
{
    if (!vm->failed)
        snprintf(vm->err, vm->err_cap, "%s%s%s", what, detail ? ": " : "", detail ? detail : "");
    vm->failed = 1;
}

static tz_val *new_val(tz_vm *vm, tz_kind kind)
{
    tz_val *v = calloc(1, sizeof(*v));

    if (!v) {
        fail(vm, "out of memory", NULL);
        return NULL;
    }
    v->kind = kind;
    v->next_alloc = vm->heap->allocs;
    vm->heap->allocs = v;
    return v;
}

void tz_heap_free(tz_heap *heap)
{
    tz_val *v = heap->allocs;

    while (v) {
        tz_val *next = v->next_alloc;
        free(v->s);
        free(v->items);
        free(v);
        v = next;
    }
    heap->allocs = NULL;
}

static void push(tz_vm *vm, tz_val *v)
{
    if (!v)
        return;
    if (vm->sp == vm->stack_cap) {
        size_t cap = vm->stack_cap ? vm->stack_cap * 2 : 256;
        tz_val **grown = cap > TZ_MAX_STACK ? NULL : realloc(vm->stack, sizeof(tz_val *) * cap);

        if (!grown) {
            fail(vm, "pickle stack too deep", NULL);
            return;
        }
        vm->stack = grown;
        vm->stack_cap = cap;
    }
    vm->stack[vm->sp++] = v;
}

static tz_val *pop(tz_vm *vm)
{
    if (vm->sp == 0) {
        fail(vm, "pickle stack underflow", NULL);
        return NULL;
    }
    return vm->stack[--vm->sp];
}

static tz_val *top(tz_vm *vm)
{
    if (vm->sp == 0) {
        fail(vm, "pickle stack underflow", NULL);
        return NULL;
    }
    return vm->stack[vm->sp - 1];
}

/* Index just above the topmost MARK. */
static size_t mark_index(tz_vm *vm)
{
    for (size_t i = vm->sp; i > 0; i--)
        if (vm->stack[i - 1]->kind == TZV_MARK)
            return i;
    fail(vm, "pickle MARK missing", NULL);
    return 0;
}

static int add_item(tz_vm *vm, tz_val *c, tz_val *item)
{
    if (c->n == c->cap) {
        size_t cap = c->cap ? c->cap * 2 : 8;
        tz_val **grown = realloc(c->items, sizeof(tz_val *) * cap);

        if (!grown) {
            fail(vm, "out of memory", NULL);
            return -1;
        }
        c->items = grown;
        c->cap = cap;
    }
    c->items[c->n++] = item;
    return 0;
}

static int need(tz_vm *vm, size_t n)
{
    if ((size_t)(vm->end - vm->p) < n) {
        fail(vm, "pickle truncated", NULL);
        return 0;
    }
    return 1;
}

static uint64_t read_le(tz_vm *vm, int n)
{
    uint64_t v = 0;

    if (!need(vm, (size_t)n))
        return 0;
    for (int i = 0; i < n; i++)
        v |= (uint64_t)vm->p[i] << (8 * i);
    vm->p += n;
    return v;
}

static void memo_put(tz_vm *vm, size_t idx, tz_val *v)
{
    if (idx > 10000000) {
        fail(vm, "pickle memo index out of range", NULL);
        return;
    }
    if (idx >= vm->memo_cap) {
        size_t cap = idx + 1 > vm->memo_cap * 2 ? idx + 1 : vm->memo_cap * 2;
        tz_val **grown = realloc(vm->memo, sizeof(tz_val *) * cap);

        if (!grown) {
            fail(vm, "out of memory", NULL);
            return;
        }
        memset(grown + vm->memo_cap, 0, sizeof(tz_val *) * (cap - vm->memo_cap));
        vm->memo = grown;
        vm->memo_cap = cap;
    }
    vm->memo[idx] = v;
}

static tz_val *memo_get(tz_vm *vm, size_t idx)
{
    if (idx >= vm->memo_cap || !vm->memo[idx]) {
        fail(vm, "pickle memo entry missing", NULL);
        return NULL;
    }
    return vm->memo[idx];
}

static tz_val *make_str(tz_vm *vm, size_t len)
{
    tz_val *v;

    if (!need(vm, len))
        return NULL;
    v = new_val(vm, TZV_STR);
    if (!v)
        return NULL;
    v->s = malloc(len + 1);
    if (!v->s) {
        fail(vm, "out of memory", NULL);
        return NULL;
    }
    memcpy(v->s, vm->p, len);
    v->s[len] = 0;
    vm->p += len;
    return v;
}

/* The only names a torch state dict needs. */
static tz_val *resolve_global(tz_vm *vm, const char *module, const char *name)
{
    static const struct { const char *name; pn_tz_dtype dtype; } storages[] = {
        { "FloatStorage", PN_TZ_F32 }, { "HalfStorage", PN_TZ_F16 }, { "BFloat16Storage", PN_TZ_BF16 },
        { "DoubleStorage", PN_TZ_F64 }, { "LongStorage", PN_TZ_I64 }, { "IntStorage", PN_TZ_I32 },
        { "ShortStorage", PN_TZ_I16 }, { "CharStorage", PN_TZ_I8 }, { "ByteStorage", PN_TZ_U8 },
        { "BoolStorage", PN_TZ_BOOL },
    };
    char full[256];
    tz_val *v = new_val(vm, TZV_GLOBAL);

    if (!v)
        return NULL;
    if (strcmp(module, "torch._utils") == 0 && strcmp(name, "_rebuild_tensor_v2") == 0) {
        v->global = TZG_REBUILD_TENSOR_V2;
        return v;
    }
    if (strcmp(module, "torch._utils") == 0 && strcmp(name, "_rebuild_parameter") == 0) {
        v->global = TZG_REBUILD_PARAMETER;
        return v;
    }
    if (strcmp(module, "collections") == 0 && strcmp(name, "OrderedDict") == 0) {
        v->global = TZG_ORDERED_DICT;
        return v;
    }
    if (strcmp(module, "torch") == 0) {
        for (size_t i = 0; i < sizeof(storages) / sizeof(storages[0]); i++) {
            if (strcmp(name, storages[i].name) == 0) {
                v->global = TZG_STORAGE;
                v->dtype = storages[i].dtype;
                return v;
            }
        }
    }
    snprintf(full, sizeof(full), "%s.%s", module, name);
    fail(vm, "refused: the file names a global that is not allowed", full);
    return NULL;
}

static int read_line(tz_vm *vm, char *out, size_t cap)
{
    size_t n = 0;

    while (vm->p < vm->end && *vm->p != '\n') {
        if (n + 1 < cap)
            out[n++] = (char)*vm->p;
        vm->p++;
    }
    if (vm->p >= vm->end) {
        fail(vm, "pickle truncated", NULL);
        return -1;
    }
    vm->p++;
    out[n] = 0;
    return 0;
}

static int64_t as_int(tz_vm *vm, const tz_val *v)
{
    if (!v || (v->kind != TZV_INT && v->kind != TZV_BOOL)) {
        fail(vm, "pickle: expected an integer", NULL);
        return 0;
    }
    return v->i;
}

static tz_val *rebuild_tensor(tz_vm *vm, const tz_val *args)
{
    const tz_val *size, *stride;
    tz_val *t;

    if (args->n < 4 || args->items[0]->kind != TZV_STORAGE ||
        (args->items[2]->kind != TZV_TUPLE && args->items[2]->kind != TZV_LIST) ||
        (args->items[3]->kind != TZV_TUPLE && args->items[3]->kind != TZV_LIST)) {
        fail(vm, "pickle: malformed _rebuild_tensor_v2 arguments", NULL);
        return NULL;
    }
    size = args->items[2];
    stride = args->items[3];
    if (size->n != stride->n || size->n > PN_TZ_MAX_DIMS) {
        fail(vm, "pickle: tensor rank not supported", NULL);
        return NULL;
    }
    t = new_val(vm, TZV_TENSOR);
    if (!t)
        return NULL;
    t->storage = args->items[0];
    t->dtype = t->storage->dtype;
    t->offset = as_int(vm, args->items[1]);
    t->ndim = (int)size->n;
    for (int d = 0; d < t->ndim; d++) {
        t->shape[d] = as_int(vm, size->items[d]);
        t->stride[d] = as_int(vm, stride->items[d]);
    }
    return t;
}

static void op_reduce(tz_vm *vm)
{
    tz_val *args = pop(vm), *fn = pop(vm), *out = NULL;

    if (vm->failed)
        return;
    if (fn->kind != TZV_GLOBAL || args->kind != TZV_TUPLE) {
        fail(vm, "refused: REDUCE on something that is not an allowed global", NULL);
        return;
    }
    switch (fn->global) {
    case TZG_ORDERED_DICT:
        out = new_val(vm, TZV_DICT);
        break;
    case TZG_REBUILD_TENSOR_V2:
        out = rebuild_tensor(vm, args);
        break;
    case TZG_REBUILD_PARAMETER:
        if (args->n >= 1 && args->items[0]->kind == TZV_TENSOR)
            out = args->items[0];
        else
            fail(vm, "pickle: malformed _rebuild_parameter arguments", NULL);
        break;
    case TZG_STORAGE:
        fail(vm, "refused: storage types cannot be called", NULL);
        break;
    }
    push(vm, out);
}

/* ('storage', <storage type>, key, location, numel) */
static void op_persid(tz_vm *vm)
{
    tz_val *pid = pop(vm), *st;

    if (vm->failed)
        return;
    if (pid->kind != TZV_TUPLE || pid->n < 5 || pid->items[0]->kind != TZV_STR ||
        strcmp(pid->items[0]->s, "storage") != 0 || pid->items[1]->kind != TZV_GLOBAL ||
        pid->items[1]->global != TZG_STORAGE || pid->items[2]->kind != TZV_STR) {
        fail(vm, "refused: persistent id is not a storage reference", NULL);
        return;
    }
    st = new_val(vm, TZV_STORAGE);
    if (!st)
        return;
    st->dtype = pid->items[1]->dtype;
    snprintf(st->key, sizeof(st->key), "%s", pid->items[2]->s);
    st->i = as_int(vm, pid->items[4]);
    push(vm, st);
}

static void collect_since_mark(tz_vm *vm, tz_val *container)
{
    size_t m = mark_index(vm);

    if (vm->failed)
        return;
    for (size_t i = m; i < vm->sp; i++)
        if (add_item(vm, container, vm->stack[i]) != 0)
            return;
    vm->sp = m - 1;
}

static void op_setitems(tz_vm *vm, int many)
{
    if (many) {
        size_t m = mark_index(vm);
        tz_val *d;

        if (vm->failed || m < 2 || (vm->sp - m) % 2) {
            fail(vm, "pickle: bad SETITEMS", NULL);
            return;
        }
        d = vm->stack[m - 2];
        if (d->kind != TZV_DICT) {
            fail(vm, "pickle: SETITEMS on a non-dict", NULL);
            return;
        }
        for (size_t i = m; i < vm->sp; i++)
            add_item(vm, d, vm->stack[i]);
        vm->sp = m - 1;
    } else {
        tz_val *v = pop(vm), *k = pop(vm), *d = top(vm);

        if (vm->failed || d->kind != TZV_DICT) {
            fail(vm, "pickle: SETITEM on a non-dict", NULL);
            return;
        }
        add_item(vm, d, k);
        add_item(vm, d, v);
    }
}

static tz_val *make_tuple_top(tz_vm *vm, size_t n)
{
    tz_val *t = new_val(vm, TZV_TUPLE);

    if (!t || vm->sp < n) {
        fail(vm, "pickle stack underflow", NULL);
        return NULL;
    }
    for (size_t i = vm->sp - n; i < vm->sp; i++)
        add_item(vm, t, vm->stack[i]);
    vm->sp -= n;
    return t;
}

/* One opcode; returns 1 at STOP. */
static int step(tz_vm *vm)
{
    uint8_t op;
    tz_val *v;
    char module[128], name[128];

    if (!need(vm, 1))
        return 0;
    op = *vm->p++;
    switch (op) {
    case 0x80: read_le(vm, 1); break;                                          /* PROTO */
    case 0x95: read_le(vm, 8); break;                                          /* FRAME */
    case '}': push(vm, new_val(vm, TZV_DICT)); break;
    case ']': push(vm, new_val(vm, TZV_LIST)); break;
    case ')': push(vm, new_val(vm, TZV_TUPLE)); break;
    case '(': push(vm, new_val(vm, TZV_MARK)); break;
    case 'q': memo_put(vm, (size_t)read_le(vm, 1), top(vm)); break;            /* BINPUT */
    case 'r': memo_put(vm, (size_t)read_le(vm, 4), top(vm)); break;            /* LONG_BINPUT */
    case 0x94: { size_t i = 0; while (i < vm->memo_cap && vm->memo[i]) i++; memo_put(vm, i, top(vm)); break; }
    case 'h': push(vm, memo_get(vm, (size_t)read_le(vm, 1))); break;           /* BINGET */
    case 'j': push(vm, memo_get(vm, (size_t)read_le(vm, 4))); break;           /* LONG_BINGET */
    case 'X': push(vm, make_str(vm, (size_t)read_le(vm, 4))); break;           /* BINUNICODE */
    case 0x8c: case 'U': case 'C': push(vm, make_str(vm, (size_t)read_le(vm, 1))); break;
    case 0x8d: case 0x8e: push(vm, make_str(vm, (size_t)read_le(vm, 8))); break;
    case 'T': case 'B': push(vm, make_str(vm, (size_t)read_le(vm, 4))); break;
    case 'c':                                                                  /* GLOBAL */
        if (read_line(vm, module, sizeof(module)) == 0 && read_line(vm, name, sizeof(name)) == 0)
            push(vm, resolve_global(vm, module, name));
        break;
    case 0x93: {                                                               /* STACK_GLOBAL */
        tz_val *n = pop(vm), *m = pop(vm);
        if (!vm->failed && m->kind == TZV_STR && n->kind == TZV_STR)
            push(vm, resolve_global(vm, m->s, n->s));
        else
            fail(vm, "pickle: bad STACK_GLOBAL", NULL);
        break;
    }
    case 'Q': op_persid(vm); break;
    case 'R': op_reduce(vm); break;
    case 'b': pop(vm); break;                         /* BUILD: state ignored, object kept */
    case 't': v = new_val(vm, TZV_TUPLE); if (v) { collect_since_mark(vm, v); push(vm, v); } break;
    case 0x85: push(vm, make_tuple_top(vm, 1)); break;
    case 0x86: push(vm, make_tuple_top(vm, 2)); break;
    case 0x87: push(vm, make_tuple_top(vm, 3)); break;
    case 'K': if ((v = new_val(vm, TZV_INT))) { v->i = (int64_t)read_le(vm, 1); push(vm, v); } break;
    case 'M': if ((v = new_val(vm, TZV_INT))) { v->i = (int64_t)read_le(vm, 2); push(vm, v); } break;
    case 'J': if ((v = new_val(vm, TZV_INT))) { v->i = (int32_t)read_le(vm, 4); push(vm, v); } break;
    case 0x8a: {                                                               /* LONG1 */
        int n = (int)read_le(vm, 1);
        uint64_t raw;
        if (n > 8) {
            fail(vm, "pickle: integer wider than 64 bits", NULL);
            break;
        }
        raw = read_le(vm, n);
        if ((v = new_val(vm, TZV_INT))) {
            v->i = (n > 0 && n < 8 && (raw >> (8 * n - 1)) & 1) ? (int64_t)(raw | (~0ull << (8 * n))) : (int64_t)raw;
            push(vm, v);
        }
        break;
    }
    case 'G': {                                                                /* BINFLOAT */
        uint64_t bits = 0;
        if (need(vm, 8)) {
            for (int i = 0; i < 8; i++)
                bits = bits << 8 | vm->p[i];
            vm->p += 8;
            if ((v = new_val(vm, TZV_FLOAT))) {
                memcpy(&v->f, &bits, 8);
                push(vm, v);
            }
        }
        break;
    }
    case 0x88: if ((v = new_val(vm, TZV_BOOL))) { v->i = 1; push(vm, v); } break;
    case 0x89: push(vm, new_val(vm, TZV_BOOL)); break;
    case 'N': push(vm, new_val(vm, TZV_NONE)); break;
    case 's': op_setitems(vm, 0); break;
    case 'u': op_setitems(vm, 1); break;
    case 'a': { tz_val *item = pop(vm), *l = top(vm); if (!vm->failed && l->kind == TZV_LIST) add_item(vm, l, item); else fail(vm, "pickle: bad APPEND", NULL); break; }
    case 'e': {
        size_t m = mark_index(vm);
        if (!vm->failed && m >= 2 && vm->stack[m - 2]->kind == TZV_LIST) {
            for (size_t i = m; i < vm->sp; i++)
                add_item(vm, vm->stack[m - 2], vm->stack[i]);
            vm->sp = m - 1;
        } else {
            fail(vm, "pickle: bad APPENDS", NULL);
        }
        break;
    }
    case '0': pop(vm); break;
    case '1': { size_t m = mark_index(vm); if (!vm->failed) vm->sp = m - 1; break; }
    case '2': push(vm, top(vm)); break;
    case '.': return 1;
    default: {
        char code[16];
        snprintf(code, sizeof(code), "0x%02x", op);
        fail(vm, "refused: unsupported pickle opcode", code);
    }
    }
    return 0;
}

tz_val *tz_unpickle(const uint8_t *buf, size_t len, tz_heap *heap, char *err, size_t err_cap)
{
    tz_vm vm = { .p = buf, .end = buf + len, .heap = heap, .err = err, .err_cap = err_cap };
    tz_val *result = NULL;

    while (!vm.failed && !step(&vm))
        ;
    if (!vm.failed)
        result = pop(&vm);
    free(vm.stack);
    free(vm.memo);
    return vm.failed ? NULL : result;
}
