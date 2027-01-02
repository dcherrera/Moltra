/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_voice_encode.c
 * @brief  POST /v1/audio/voices/encode (see openai_speech.h): the multipart form read into a
 *         pn_speech_voice_req, the backend's encode under the model's lock, the voice file out.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "openai_speech.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gateway_mode.h"
#include "multipart.h"
#include "request_id.h"
#include "usage_record.h"

#define VE_ID_MAX 64
#define VE_ERR_MAX 256
#define VE_TEXT_MAX 4096   /* bytes of reference_text / consent_text; a name is shorter */
#define VE_NAME_MAX 256

void oai_voice_fields_free(oai_voice_fields *f)
{
    free(f->model);
    free(f->reference_text);
    free(f->speaker_name);
    free(f->consent_text);
}

/* A text field as a NUL-terminated copy: 0; 1 when absent (optional); -1 with the 400 sent. */
static int text_field(int fd, const pn_mp_form *form, const char *name, size_t max, int required, char **out)
{
    const pn_mp_part *p = pn_mp_find(form, name);
    char msg[160];

    *out = NULL;
    if (!p || p->data.len == 0) {
        if (!required)
            return 1;
        snprintf(msg, sizeof(msg), "'%s' is required", name);
        hs_send_openai_error(fd, 400, "invalid_request_error", "missing_required_parameter", name, msg);
        return -1;
    }
    if (p->data.len > max || memchr(p->data.ptr, '\0', p->data.len)) {
        snprintf(msg, sizeof(msg), "'%s' must be text of at most %zu bytes", name, max);
        hs_send_openai_error(fd, 400, "invalid_request_error", "invalid_value", name, msg);
        return -1;
    }
    if (!(*out = strndup(p->data.ptr, p->data.len))) {
        hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "out of memory");
        return -1;
    }
    return 0;
}

/* A file field: 0 with its bytes, or -1 with the 400 sent. */
static int file_field(int fd, const pn_mp_form *form, const char *name, const void **data, size_t *len)
{
    const pn_mp_part *p = pn_mp_find(form, name);
    char msg[160];

    if (!p || p->data.len == 0) {
        snprintf(msg, sizeof(msg), "'%s' (a WAV file) is required", name);
        hs_send_openai_error(fd, 400, "invalid_request_error", "missing_required_parameter", name, msg);
        return -1;
    }
    *data = p->data.ptr;
    *len = p->data.len;
    return 0;
}

int oai_voice_encode_parse(int fd, const hs_request *req, pn_speech_voice_req *vreq, oai_voice_fields *f)
{
    char boundary[PN_MP_MAX_BOUNDARY + 1];
    pn_mp_form *form;
    int rc;

    memset(vreq, 0, sizeof(*vreq));
    memset(f, 0, sizeof(*f));
    if (req->body_len > PN_SP_VOICE_UPLOAD_MAX) {
        hs_send_openai_error(fd, 413, "invalid_request_error", "file_too_large", NULL,
                             "the upload is over 25 MB");
        return -1;
    }
    if (!(form = malloc(sizeof(*form)))) {
        hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "out of memory");
        return -1;
    }
    rc = pn_mp_boundary(req->content_type, boundary);
    if (rc == PN_MP_OK)
        rc = pn_mp_parse(req->body, req->body ? req->body_len : 0, boundary, form);
    if (rc != PN_MP_OK) {
        hs_send_openai_error(fd, 400, "invalid_request_error", "invalid_multipart", NULL, pn_mp_strerror(rc));
        free(form);
        return -1;
    }
    rc = text_field(fd, form, "model", VE_NAME_MAX, 0, &f->model) < 0 ||
         file_field(fd, form, "reference", &vreq->reference, &vreq->reference_len) != 0 ||
         file_field(fd, form, "consent_audio", &vreq->consent, &vreq->consent_len) != 0 ||
         text_field(fd, form, "reference_text", VE_TEXT_MAX, 0, &f->reference_text) < 0 ||
         text_field(fd, form, "speaker_name", VE_NAME_MAX, 1, &f->speaker_name) != 0 ||
         text_field(fd, form, "consent_text", VE_TEXT_MAX, 1, &f->consent_text) != 0;
    free(form);
    if (rc) {
        oai_voice_fields_free(f);
        return -1;
    }
    vreq->reference_text = f->reference_text ? f->reference_text : "";
    vreq->speaker_name = f->speaker_name;
    vreq->consent_text = f->consent_text;
    return 0;
}

const char *oai_voice_encode_answer(int client_fd, const oai_speech_target *target, const pn_speech_voice_req *vreq)
{
    const pn_speech_backend *be = oai_speech_backend();
    pn_bytes voice = { 0 };
    char err[VE_ERR_MAX] = "", extra[HS_THREAD_HEADERS_MAX], mine[48];
    const char *had;
    double similarity = 0.0;
    int rc;

    if (!oai_speech_model_speaks(target->model)) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model does not speak");
        return "error";
    }
    if (!be->encode || !(be->clones && be->clones(target->model))) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model has preset voices only (see GET /v1/audio/voices); it clones no voice");
        return "error";
    }
    pthread_mutex_lock(target->lock);
    rc = be->encode(target->model, vreq, &voice, &similarity, err, sizeof(err));
    pthread_mutex_unlock(target->lock);
    if (rc == 1) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "voice_check_failed", NULL,
                             err[0] ? err : "the voice did not pass its checks");
        pn_bytes_free(&voice);
        return "refused";
    }
    if (rc != 0 || !voice.data || voice.len == 0) {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL,
                             rc != 0 && err[0] ? err : "voice encoding failed");
        pn_bytes_free(&voice);
        return "error";
    }
    had = hs_thread_response_headers();
    snprintf(mine, sizeof(mine), "X-Voice-Similarity: %.4f\r\n", similarity);
    const int w = snprintf(extra, sizeof(extra), "%s%s", had, mine);
    if (w > 0 && (size_t)w < sizeof(extra))   /* a header block that does not fit is not sent cut */
        hs_set_thread_response_headers(extra);
    hs_send_body(client_fd, 200, "application/octet-stream", (const char *)voice.data, voice.len);
    pn_bytes_free(&voice);
    return "stop";
}

void oai_handle_voice_encode(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[VE_ID_MAX];
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL, *finish;
    pn_usage_counts usage = { 0 };
    pn_speech_voice_req vreq;
    oai_voice_fields f;
    mr_entry *entry;

    pn_request_id_new("ve-", id, sizeof(id));
    if (oai_voice_encode_parse(client_fd, req, &vreq, &f) != 0) {
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        return;
    }
    if (!(entry = oai_speech_route(client_fd, reg, f.model))) {
        pn_usage_line_log(id, tenant, f.model, &usage, "error");
        oai_voice_fields_free(&f);
        return;
    }
    oai_speech_target target = { entry->name, entry->model, &entry->gen_lock, 1 };
    finish = oai_voice_encode_answer(client_fd, &target, &vreq);
    usage.choices = strcmp(finish, "stop") == 0;
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    oai_voice_fields_free(&f);
}
