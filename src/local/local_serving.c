/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   local_serving.c
 * @brief  Implementation of the serving choice, loaded-row numbers and load cancel (see local_serving.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */

#include "local_serving.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/moltra.h"
#include "../serve/json_reader.h"
#include "../serve/model_registry.h"
#include "loaded_set.h"
#include "local_file_io.h"
#include "local_load.h"

static const struct {
    const char *name;
    unsigned cap;
} k_caps[] = { { "chat", PN_CAP_CHAT }, { "embeddings", PN_CAP_EMBED }, { "transcription", PN_CAP_TRANSCRIBE },
               { "speech", PN_CAP_SPEECH }, { "interpolation", PN_CAP_INTERPOLATE }, { "image", PN_CAP_IMAGE } };
#define N_CAPS ((int)(sizeof(k_caps) / sizeof(k_caps[0])))

static pthread_mutex_t g_serving_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_serving[N_CAPS][PN_CAT_ID_MAX];   /* the chosen model per capability; "" = none chosen */

static int g_restored;   /* <state-dir>/serving.json read (once per process) */

static int cap_index(const char *name)
{
    for (int i = 0; name && i < N_CAPS; i++)
        if (strcmp(k_caps[i].name, name) == 0)
            return i;
    return -1;
}

/* ---- the choices kept across restarts ---------------------------------------------------------- */

int pn_local_serving_save(const char *path)
{
    json_writer jw;

    if (!path || !jw_init(&jw))
        return -1;
    jw_raw(&jw, "{");
    pthread_mutex_lock(&g_serving_lock);
    for (int ci = 0; ci < N_CAPS; ci++) {
        jw_printf(&jw, "%s\"%s\":", ci ? "," : "", k_caps[ci].name);
        if (g_serving[ci][0])
            jw_string(&jw, g_serving[ci]);
        else
            jw_raw(&jw, "null");
    }
    pthread_mutex_unlock(&g_serving_lock);
    jw_raw(&jw, "}\n");
    int rc = pn_local_write_file_atomic(path, jw.data, strlen(jw.data), 0600);
    jw_free(&jw);
    return rc;
}

int pn_local_serving_restore(const char *path)
{
    char *text = NULL;
    size_t len = 0;

    if (!path || pn_local_read_file(path, 64u << 10, &text, &len) != 0)
        return -1;
    jr_value *root = jr_parse(text);
    free(text);
    if (!root)
        return -1;
    pthread_mutex_lock(&g_serving_lock);
    for (int ci = 0; ci < N_CAPS; ci++) {
        const char *id = jr_as_string(jr_object_get(root, k_caps[ci].name));
        if (id && *id && strlen(id) < sizeof(g_serving[ci]))
            snprintf(g_serving[ci], sizeof(g_serving[ci]), "%s", id);
    }
    pthread_mutex_unlock(&g_serving_lock);
    jr_free(root);
    return 0;
}

int pn_local_serving_chosen(const char *capability, char *out, size_t cap)
{
    int ci = cap_index(capability);

    if (ci < 0)
        return -1;
    pthread_mutex_lock(&g_serving_lock);
    snprintf(out, cap, "%s", g_serving[ci]);
    pthread_mutex_unlock(&g_serving_lock);
    return out[0] ? 0 : -1;
}

static void serving_path(const pn_local_ctx *ctx, char *out, size_t cap)
{
    if (!ctx->state_dir[0] || pn_local_path_join(out, cap, ctx->state_dir, "serving.json") != 0)
        out[0] = '\0';
}

/* The choices kept before the restart, the first time one is needed. */
static void restore_once(pn_local_ctx *ctx)
{
    char path[PN_LOCAL_PATH_MAX + 16];

    pthread_mutex_lock(&g_serving_lock);
    int done = g_restored;
    g_restored = 1;
    pthread_mutex_unlock(&g_serving_lock);
    serving_path(ctx, path, sizeof(path));
    if (!done && path[0])
        pn_local_serving_restore(path);
}

/* What the registry's copy of `id` can do (PN_CAP_*), and its status; 0 caps when it is not resident. */
static unsigned model_caps(pn_local_ctx *ctx, const char *id, pn_model_status *st)
{
    mr_entry *e = ctx->reg ? mr_acquire(ctx->reg, id) : NULL;
    unsigned caps = 0;

    if (st)
        memset(st, 0, sizeof(*st));
    if (!e)
        return 0;
    caps = pn_model_caps(e->model);
    if (st)
        pn_model_status_get(e->model, st);
    mr_release(ctx->reg, e);
    return caps;
}

/* Is `id` loaded here (in the loaded set) with capability `ci`? */
static int loaded_with(pn_local_ctx *ctx, const char *id, int ci)
{
    pn_loaded_entry list[PN_LOADED_MAX];
    int n = ctx->loaded ? pn_loaded_set_list(ctx->loaded, list, PN_LOADED_MAX) : 0;

    for (int i = 0; i < n; i++)
        if (strcmp(list[i].catalog_id, id) == 0)
            return (model_caps(ctx, id, NULL) & k_caps[ci].cap) != 0;
    return 0;
}

static int serving_of_index(pn_local_ctx *ctx, int ci, char *out, size_t cap)
{
    pn_loaded_entry list[PN_LOADED_MAX];
    char chosen[PN_CAT_ID_MAX];

    restore_once(ctx);
    pthread_mutex_lock(&g_serving_lock);
    snprintf(chosen, sizeof(chosen), "%s", g_serving[ci]);
    pthread_mutex_unlock(&g_serving_lock);
    if (chosen[0] && loaded_with(ctx, chosen, ci)) {
        snprintf(out, cap, "%s", chosen);
        return 0;
    }
    int n = ctx->loaded ? pn_loaded_set_list(ctx->loaded, list, PN_LOADED_MAX) : 0;
    for (int i = 0; i < n; i++) {
        if (model_caps(ctx, list[i].catalog_id, NULL) & k_caps[ci].cap) {
            snprintf(out, cap, "%s", list[i].catalog_id);
            return 0;
        }
    }
    return -1;
}

int pn_local_serving_of(pn_local_ctx *ctx, const char *capability, char *out, size_t cap)
{
    int ci = cap_index(capability);
    return ci < 0 ? -1 : serving_of_index(ctx, ci, out, cap);
}

static uint64_t status_mem_bytes(const pn_model_status *st)
{
    return st->host_bytes ? st->host_bytes : st->weights_bytes;
}

uint64_t pn_local_model_mem_bytes(pn_local_ctx *ctx, const char *name)
{
    pn_model_status st;
    model_caps(ctx, name, &st);   /* zeroed when not loaded */
    return status_mem_bytes(&st);
}

int pn_local_write_row_stats(json_writer *jw, pn_local_ctx *ctx, const char *catalog_id)
{
    pn_model_status st;
    unsigned caps = model_caps(ctx, catalog_id, &st);
    char id[PN_CAT_ID_MAX];
    int first = 1;

    if (!caps)
        return 0;
    jw_raw(jw, ",\"capabilities\":[");
    for (int i = 0; i < N_CAPS; i++) {
        if (!(caps & k_caps[i].cap))
            continue;
        jw_printf(jw, "%s\"%s\"", first ? "" : ",", k_caps[i].name);
        first = 0;
    }
    jw_printf(jw, "],\"mem_bytes\":%llu,\"decode_tok_s\":%.2f,\"rtf_p50\":%.4f,\"rtf_last\":%.4f",
              (unsigned long long)status_mem_bytes(&st), st.decode_tok_s, st.rtf_p50,
              st.rtf_last);
    /* where it runs ("cpu", "metal", ...) and, when that is not what its profile asked, why */
    jw_raw(jw, ",\"backend\":");
    jw_string(jw, st.backend ? st.backend : "cpu");
    jw_raw(jw, ",\"backend_note\":");
    jw_string(jw, st.backend_note ? st.backend_note : "");
    jw_raw(jw, ",\"serving\":[");
    first = 1;
    for (int i = 0; i < N_CAPS; i++) {
        if (serving_of_index(ctx, i, id, sizeof(id)) != 0 || strcmp(id, catalog_id) != 0)
            continue;
        jw_printf(jw, "%s\"%s\"", first ? "" : ",", k_caps[i].name);
        first = 0;
    }
    jw_raw(jw, "]");
    return 1;
}

static void send_serving(int cfd, pn_local_ctx *ctx)
{
    json_writer jw;
    char id[PN_CAT_ID_MAX];

    if (!jw_init(&jw)) {
        hs_send_error(cfd, 500, "server_error", "oom");
        return;
    }
    jw_raw(&jw, "{\"serving\":{");
    for (int i = 0; i < N_CAPS; i++) {
        jw_printf(&jw, "%s\"%s\":", i ? "," : "", k_caps[i].name);
        if (serving_of_index(ctx, i, id, sizeof(id)) == 0)
            jw_string(&jw, id);
        else
            jw_raw(&jw, "null");
    }
    jw_raw(&jw, "}}");
    hs_send_json(cfd, 200, jw.data);
    jw_free(&jw);
}

static void set_serving(int cfd, pn_local_ctx *ctx, const jr_value *body)
{
    const char *capability = jr_as_string(jr_object_get(body, "capability"));
    const char *id = jr_as_string(jr_object_get(body, "catalog_id"));
    int ci = cap_index(capability);
    char why[PN_CAT_ID_MAX + 64];

    if (ci < 0 || !id || !*id) {
        hs_send_error(cfd, 400, "invalid_request_error",
                      "capability (chat, embeddings or transcription) and catalog_id are required");
        return;
    }
    if (!loaded_with(ctx, id, ci)) {
        snprintf(why, sizeof(why), "%s is not loaded here with %s", id, capability);
        hs_send_error(cfd, 404, "not_loaded", why);
        return;
    }
    restore_once(ctx);   /* an older choice must not overwrite this one later */
    pthread_mutex_lock(&g_serving_lock);
    snprintf(g_serving[ci], sizeof(g_serving[ci]), "%s", id);
    pthread_mutex_unlock(&g_serving_lock);
    char path[PN_LOCAL_PATH_MAX + 16];
    serving_path(ctx, path, sizeof(path));
    if (path[0] && pn_local_serving_save(path) != 0)
        fprintf(stderr, "local: could not keep the serving choice in %s\n", path);
    send_serving(cfd, ctx);
}

static void cancel_load(int cfd, const jr_value *body)
{
    const char *id = body ? jr_as_string(jr_object_get(body, "catalog_id")) : NULL;
    char err[PN_CAT_ID_MAX + 64];
    json_writer jw;

    if (pn_local_load_cancel(id, err, sizeof(err)) != 0) {
        hs_send_error(cfd, 404, "no_load", err);
        return;
    }
    if (!jw_init(&jw)) {
        hs_send_error(cfd, 500, "server_error", "oom");
        return;
    }
    jw_raw(&jw, "{\"cancelling\":");
    if (id && *id)
        jw_string(&jw, id);
    else
        jw_raw(&jw, "true");
    jw_raw(&jw, "}");
    hs_send_json(cfd, 200, jw.data);
    jw_free(&jw);
}

int pn_local_serving_routes(int cfd, pn_local_ctx *ctx, const hs_request *req)
{
    const int post = strcmp(req->method, "POST") == 0;

    if (strcmp(req->path, "/local/models/serving") == 0 && strcmp(req->method, "GET") == 0) {
        send_serving(cfd, ctx);
        return 1;
    }
    if (!post || (strcmp(req->path, "/local/models/serving") != 0 &&
                  strcmp(req->path, "/local/models/load/cancel") != 0))
        return 0;
    jr_value *body = req->body ? jr_parse(req->body) : NULL;
    if (strcmp(req->path, "/local/models/load/cancel") == 0)
        cancel_load(cfd, body && jr_kind(body) == JR_OBJECT ? body : NULL);
    else if (!body || jr_kind(body) != JR_OBJECT)
        hs_send_error(cfd, 400, "invalid_request_error", "a JSON object body is required");
    else
        set_serving(cfd, ctx, body);
    jr_free(body);
    return 1;
}
