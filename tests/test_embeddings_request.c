/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Unit tests for the wire half of POST /v1/embeddings (embeddings_request.h):
 * request parsing and refusals, the `dimensions` truncation, and the response
 * body (float text that parses back to the same float32, base64 as
 * little-endian float32). Pure C, no model.
 */

#include "lib/test.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/serve/base64.h"
#include "../src/serve/embeddings_request.h"
#include "../src/serve/json_reader.h"

static void test_parse_string_input(void)
{
    pn_embed_request req;
    pn_embed_refusal why;
    ASSERT_INT_EQ(pn_embed_request_parse("{\"input\":\"hello\",\"model\":\"m\"}", &req, &why), 0);
    ASSERT_INT_EQ(req.n_inputs, 1);
    ASSERT_STR_EQ(req.inputs[0], "hello");
    ASSERT_STR_EQ(req.model, "m");
    ASSERT_FALSE(req.base64);
    ASSERT_INT_EQ(req.dimensions, 0);
    pn_embed_request_free(&req);
}

static void test_parse_array_and_options(void)
{
    pn_embed_request req;
    pn_embed_refusal why;
    const char *body = "{\"input\":[\"a\",\"b\",\"c\"],\"encoding_format\":\"base64\","
                       "\"dimensions\":256,\"user\":\"u1\"}";
    ASSERT_INT_EQ(pn_embed_request_parse(body, &req, &why), 0);
    ASSERT_INT_EQ(req.n_inputs, 3);
    ASSERT_STR_EQ(req.inputs[2], "c");
    ASSERT_NULL(req.model);
    ASSERT_TRUE(req.base64);
    ASSERT_INT_EQ(req.dimensions, 256);
    pn_embed_request_free(&req);
}

static void expect_refusal(const char *body, const char *code, const char *param)
{
    pn_embed_request req;
    pn_embed_refusal why = {0};
    ASSERT_INT_EQ(pn_embed_request_parse(body, &req, &why), -1);
    ASSERT_STR_EQ(why.code, code);
    if (param)
        ASSERT_STR_EQ(why.param, param);
    else
        ASSERT_NULL(why.param);
}

static void test_refusals(void)
{
    expect_refusal("not json", "invalid_json", NULL);
    expect_refusal("[\"a\"]", "invalid_json", NULL);
    expect_refusal("{}", "missing_required_parameter", "input");
    expect_refusal("{\"input\":\"\"}", "invalid_input", "input");
    expect_refusal("{\"input\":[]}", "invalid_input", "input");
    expect_refusal("{\"input\":[\"a\",\"\"]}", "invalid_input", "input");
    expect_refusal("{\"input\":[1,2,3]}", "unsupported_parameter", "input");
    expect_refusal("{\"input\":[[1,2]]}", "unsupported_parameter", "input");
    expect_refusal("{\"input\":7}", "unsupported_parameter", "input");
    expect_refusal("{\"input\":\"a\",\"model\":3}", "invalid_type", "model");
    expect_refusal("{\"input\":\"a\",\"encoding_format\":\"int8\"}", "unsupported_parameter",
                   "encoding_format");
    expect_refusal("{\"input\":\"a\",\"dimensions\":0}", "invalid_value", "dimensions");
    expect_refusal("{\"input\":\"a\",\"dimensions\":1.5}", "invalid_value", "dimensions");
    expect_refusal("{\"input\":\"a\",\"dimensions\":\"64\"}", "invalid_value", "dimensions");
}

static void test_input_cap(void)
{
    /* 2048 inputs pass, 2049 are refused. */
    size_t cap = 16 + 4 * 2049;
    char *body = malloc(cap);
    for (int n = 2048; n <= 2049; n++) {
        size_t len = (size_t)snprintf(body, cap, "{\"input\":[");
        for (int i = 0; i < n; i++)
            len += (size_t)snprintf(body + len, cap - len, i ? ",\"x\"" : "\"x\"");
        snprintf(body + len, cap - len, "]}");
        pn_embed_request req;
        pn_embed_refusal why;
        int rc = pn_embed_request_parse(body, &req, &why);
        ASSERT_INT_EQ(rc, n == 2048 ? 0 : -1);
        if (rc == 0)
            pn_embed_request_free(&req);
    }
    free(body);
}

static void test_truncate_renormalises(void)
{
    float v[4] = { 3.0f, 4.0f, 12.0f, 0.0f };
    pn_embed_truncate(v, 4, 2);
    ASSERT_FLT_NEAR(v[0], 0.6f, 1e-7f);
    ASSERT_FLT_NEAR(v[1], 0.8f, 1e-7f);
    float w[3] = { 1.0f, 2.0f, 3.0f };
    pn_embed_truncate(w, 3, 3);   /* keep == dim: untouched */
    ASSERT_TRUE(w[0] == 1.0f && w[1] == 2.0f && w[2] == 3.0f);
}

static void test_response_floats_round_trip(void)
{
    float vecs[2 * 3] = { 0.1f, -1.0f / 3.0f, 1e-8f, 0.70710677f, -0.5f, 3.4028235e38f };
    char *json = pn_embed_response_json(vecs, 2, 3, false, "m", 7);
    ASSERT_NOT_NULL(json);
    jr_value *root = jr_parse(json);
    ASSERT_NOT_NULL(root);
    ASSERT_STR_EQ(jr_as_string(jr_object_get(root, "object")), "list");
    ASSERT_STR_EQ(jr_as_string(jr_object_get(root, "model")), "m");
    const jr_value *usage = jr_object_get(root, "usage");
    ASSERT_INT_EQ((int)jr_as_number(jr_object_get(usage, "prompt_tokens"), -1), 7);
    ASSERT_INT_EQ((int)jr_as_number(jr_object_get(usage, "total_tokens"), -1), 7);
    const jr_value *data = jr_object_get(root, "data");
    ASSERT_INT_EQ(jr_array_len(data), 2);
    for (int i = 0; i < 2; i++) {
        const jr_value *item = jr_array_get(data, i);
        ASSERT_INT_EQ((int)jr_as_number(jr_object_get(item, "index"), -1), i);
        const jr_value *emb = jr_object_get(item, "embedding");
        ASSERT_INT_EQ(jr_array_len(emb), 3);
        for (int j = 0; j < 3; j++)
            ASSERT_TRUE((float)jr_as_number(jr_array_get(emb, j), 0) == vecs[i * 3 + j]);
    }
    jr_free(root);
    free(json);
}

static void test_response_base64_is_le_float32(void)
{
    float vec[2] = { 1.0f, -2.5f };
    char *json = pn_embed_response_json(vec, 1, 2, true, "m", 1);
    jr_value *root = jr_parse(json);
    const jr_value *item = jr_array_get(jr_object_get(root, "data"), 0);
    size_t n = 0;
    unsigned char *bytes = pn_base64_decode(jr_as_string(jr_object_get(item, "embedding")), &n);
    ASSERT_NOT_NULL(bytes);
    ASSERT_INT_EQ((int)n, 8);
    /* 1.0f = 0x3f800000, -2.5f = 0xc0200000, little-endian. */
    static const unsigned char want[8] = { 0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0 };
    ASSERT_TRUE(bytes && memcmp(bytes, want, 8) == 0);
    free(bytes);
    jr_free(root);
    free(json);
}

int main(void)
{
    printf("=== embeddings request ===\n\n");
    RUN_TEST(parse_string_input);
    RUN_TEST(parse_array_and_options);
    RUN_TEST(refusals);
    RUN_TEST(input_cap);
    RUN_TEST(truncate_renormalises);
    RUN_TEST(response_floats_round_trip);
    RUN_TEST(response_base64_is_le_float32);
    TEST_REPORT();
    return __ft_failed == 0 ? 0 : 1;
}
