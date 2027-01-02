/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_local_catalog.c — Pantheon Local E1/E4/E7: the accepted catalog.
 * Signed fixtures (TEST ONLY keys) are accepted, persisted and survive a
 * reopen; an older version is refused (rollback) and so is a tampered or an
 * unsigned one; a build that trusts no key refuses everything; refresh over
 * curl (file://) works; manifest validation refuses bad fields; matching ranks
 * fitting profiles first and gives the reason for the rest; files[].unit_types
 * picks the files a unit type needs and refuses unknown types; a
 * model may have one weights file per unit type (Qwen3.6: the K80 GGUF, the
 * p150 metadata GGUF), exactly one for each profile.
 */

#include "local_test_support.h"

#include "../src/local/catalog.h"
#include "../src/local/catalog_match.h"
#include "../src/local/curl_runner.h"
#include "../src/local/load_options.h"

#define FX    "tests/local/fixtures/"
#define STATE "build/test_local/catalog"
#define GIB(n) ((uint64_t)(n) << 30)

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) n = 0;
    b[n] = '\0';
    fclose(f);
    if (len) *len = (size_t)n;
    return b;
}

static int test_keys(pn_minisign_pubkey *k)
{
    char *t = slurp(FX "test_catalog.pub", NULL);
    int ok = t && pn_minisign_parse_pubkey(t, k) == 0;
    free(t);
    return ok ? 1 : 0;
}

static int accept_file(pn_catalog *c, const char *json, const char *sig, char *err)
{
    size_t len = 0;
    char *m = slurp(json, &len), *s = sig ? slurp(sig, NULL) : NULL;
    int rc = pn_catalog_accept(c, m, len, s, err, 256);
    free(m);
    free(s);
    return rc;
}

static void test_accept_and_rollback(void)
{
    pn_minisign_pubkey k;
    char err[256];

    printf("accept_and_rollback:\n");
    lt_clean_dir(STATE);
    lt_make_dir(STATE);
    int nk = test_keys(&k);
    pn_catalog *c = pn_catalog_open(STATE, &k, nk);
    CHECK(c && pn_catalog_version(c) == -1, "empty at first");
    CHECK(accept_file(c, FX "catalog_v1.json", NULL, err) == -1, "unsigned refused");
    CHECK(accept_file(c, FX "catalog_v2_tampered.json", FX "catalog_v2_tampered.json.minisig",
                      err) == -1, "tampered refused");
    CHECK(accept_file(c, FX "catalog_v2.json", FX "catalog_v2.json.minisig", err) == 0,
          "v2 accepted");
    CHECK(pn_catalog_version(c) == 2, "version 2");
    CHECK(accept_file(c, FX "catalog_v1.json", FX "catalog_v1.json.minisig", err) == -1 &&
          strstr(err, "rollback"), "v1 after v2 refused (rollback)");
    CHECK(accept_file(c, FX "catalog_v2.json", FX "catalog_v2.json.minisig", err) == 0,
          "same version again accepted");
    pn_catalog_close(c);

    c = pn_catalog_open(STATE, &k, nk);
    CHECK(pn_catalog_version(c) == 2, "accepted catalog survives a reopen (offline boot)");
    pn_catalog_manifest *m = pn_catalog_snapshot(c);
    CHECK(m && m->n_models == 3, "snapshot has 3 models");
    free(m);
    pn_catalog_close(c);

    lt_clean_dir(STATE "/nokeys");
    lt_make_dir(STATE "/nokeys");
    c = pn_catalog_open(STATE "/nokeys", &k, 0);
    CHECK(accept_file(c, FX "catalog_v2.json", FX "catalog_v2.json.minisig", err) == -1 &&
          strstr(err, "trusts no catalog key"), "a build with no key refuses everything");
    pn_catalog_close(c);
}

static void test_refresh_file_url(void)
{
    pn_minisign_pubkey k;
    char err[256], url[1200], cwd[1024];

    printf("refresh_file_url:\n");
    lt_clean_dir(STATE "/refresh");
    lt_make_dir(STATE "/refresh");
    int nk = test_keys(&k);
    pn_catalog *c = pn_catalog_open(STATE "/refresh", &k, nk);
    if (!getcwd(cwd, sizeof(cwd))) cwd[0] = '\0';
    snprintf(url, sizeof(url), "file://%s/" FX "catalog_v1.json", cwd);
    CHECK(pn_catalog_refresh(c, url, PN_CURL_PROTOCOLS_HTTPS, err, sizeof(err)) == -1,
          "file:// refused under https-only");
    CHECK(pn_catalog_refresh(c, url, "=file", err, sizeof(err)) == 0 && pn_catalog_version(c) == 1,
          "fetched + verified over curl");
    snprintf(url, sizeof(url), "file://%s/" FX "nope.json", cwd);
    CHECK(pn_catalog_refresh(c, url, "=file", err, sizeof(err)) == -1, "missing manifest refused");
    pn_catalog_close(c);
}

/* Rename: a default box tries the new catalog URL, then the old one. */
static void test_refresh_fallback(void)
{
    pn_minisign_pubkey k;
    char err[256], good[1200], gone[1200], cwd[1024];

    printf("refresh_fallback:\n");
    lt_clean_dir(STATE "/fallback");
    lt_make_dir(STATE "/fallback");
    int nk = test_keys(&k);
    pn_catalog *c = pn_catalog_open(STATE "/fallback", &k, nk);
    if (!getcwd(cwd, sizeof(cwd))) cwd[0] = '\0';
    snprintf(good, sizeof(good), "file://%s/" FX "catalog_v1.json", cwd);
    snprintf(gone, sizeof(gone), "file://%s/" FX "nope.json", cwd);
    CHECK(pn_catalog_refresh_fallback(c, gone, "", "=file", err, sizeof(err)) == -1 &&
          pn_catalog_version(c) == -1, "new URL missing, no fallback: refused");
    CHECK(pn_catalog_refresh_fallback(c, gone, gone, "=file", err, sizeof(err)) == -1 &&
          strstr(err, "fallback:"), "both missing: refused with both reasons");
    CHECK(pn_catalog_refresh_fallback(c, gone, good, "=file", err, sizeof(err)) == 0 &&
          pn_catalog_version(c) == 1, "new URL missing: the old URL's catalog is used");
    CHECK(pn_catalog_refresh_fallback(c, good, gone, "=file", err, sizeof(err)) == 0 &&
          pn_catalog_version(c) == 1, "new URL works: the fallback is not needed");
    pn_catalog_close(c);
}

static void test_validation(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *good = slurp(FX "catalog_v1.json", NULL);

    printf("validation:\n");
    CHECK(pn_cat_manifest_parse(good, m, err, sizeof(err)) == 0, "fixture parses");
    const char *swaps[][2] = {
        { "\"teamide/test-fixtures\"", "\"someone/else\"" },
        { "\"0123456789abcdef0123456789abcdef01234567\"", "\"main\"" },
        { "\"big-two-gpu.gguf\"", "\"../etc/passwd\"" },
        { "\"min_p\": 0", "\"min_p\": 0.1" },
        { "\"8k\": 10.0", "\"8k\": 0" },
        { "\"schema\": 1", "\"schema\": 9" },
    };
    for (size_t i = 0; i < sizeof(swaps) / sizeof(swaps[0]); i++) {
        char *bad = strdup(good), *at = strstr(bad, swaps[i][0]);
        char buf[16384];
        if (!at) { CHECK(0, swaps[i][0]); free(bad); continue; }
        snprintf(buf, sizeof(buf), "%.*s%s%s", (int)(at - bad), bad, swaps[i][1],
                 at + strlen(swaps[i][0]));
        CHECK(pn_cat_manifest_parse(buf, m, err, sizeof(err)) == -1, swaps[i][1]);
        free(bad);
    }
    {   /* HF org names are case-insensitive: any casing of our org is accepted */
        const char *cases[] = { "TeamIDE", "TEAMIDE", "teamide" };
        for (size_t i = 0; i < 3; i++) {
            char *c = strdup(good), *at = strstr(c, "\"teamide/test-fixtures\"");
            char buf[16384];
            if (!at) { CHECK(0, "org fixture"); free(c); continue; }
            snprintf(buf, sizeof(buf), "%.*s\"%s/test-fixtures\"%s", (int)(at - c), c, cases[i],
                     at + strlen("\"teamide/test-fixtures\""));
            CHECK(pn_cat_manifest_parse(buf, m, err, sizeof(err)) == 0, cases[i]);
            free(c);
        }
    }
    free(good);
    free(m);
}

static void make_k80(pn_hw_report *hw, int cards, int busy_unit)
{
    memset(hw, 0, sizeof(*hw));
    for (int c = 0; c < cards; c++) {
        hw->cards[c].id = c;
        snprintf(hw->cards[c].type, sizeof(hw->cards[c].type), "k80");
        hw->cards[c].first_unit = 2 * c;
        hw->cards[c].n_units = 2;
        for (int k = 0; k < 2; k++) {
            pn_hw_unit *u = &hw->units[2 * c + k];
            u->id = u->die = 2 * c + k;
            u->card = c;
            snprintf(u->type, sizeof(u->type), "k80-gpu");
            u->mem_total = u->mem_free = GIB(11);
        }
    }
    hw->n_cards = cards;
    hw->n_units = 2 * cards;
    if (busy_unit >= 0)
        hw->units[busy_unit].n_models = 1;
}

static void test_match(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    pn_cat_match e[PN_CAT_MAX_ENTRIES];
    pn_hw_report hw;
    char err[256], *text = slurp(FX "catalog_v1.json", NULL);

    printf("match:\n");
    pn_cat_manifest_parse(text, m, err, sizeof(err));
    make_k80(&hw, 2, -1);
    int n = pn_cat_match_profiles(m, &hw, GIB(8), e, PN_CAT_MAX_ENTRIES);
    CHECK(n == 4, "4 profiles");
    CHECK(e[0].fits && strcmp(e[0].profile->id, "k80-pair") == 0, "rank 1 fit first: k80-pair");
    CHECK(e[1].fits && strcmp(e[1].profile->id, "k80-one") == 0, "then k80-one (rank 2)");
    CHECK(!e[2].fits && strcmp(e[2].profile->id, "p150-one") == 0 &&
          strcmp(e[2].reason, "needs 1 p150, this box has 0") == 0, "p150 greyed with reason");
    CHECK(!e[3].fits && strcmp(e[3].profile->id, "cpu") == 0, "cpu greyed on a K80 box");

    make_k80(&hw, 1, 0);   /* one card, one GPU busy */
    n = pn_cat_match_profiles(m, &hw, GIB(8), e, PN_CAT_MAX_ENTRIES);
    CHECK(e[0].fits && strcmp(e[0].profile->id, "k80-one") == 0, "only k80-one fits now");
    const pn_cat_match *pair = NULL;
    for (int i = 0; i < n; i++)
        if (strcmp(e[i].profile->id, "k80-pair") == 0) pair = &e[i];
    CHECK(pair && !pair->fits &&
          strcmp(pair->reason, "needs 2 free k80-gpu on one card, you have 1") == 0,
          "k80-pair greyed: needs 2 free GPUs on one card");
    free(text);
    free(m);
}

/* Parse `json` with `from` swapped for `to`; 0 or -1. */
static int parse_swapped(const char *json, const char *from, const char *to,
                         pn_catalog_manifest *m, char *err)
{
    const char *at = strstr(json, from);
    char *buf = malloc(strlen(json) + strlen(to) + 1);
    int rc;

    if (!at || !buf) {
        free(buf);
        return 1;
    }
    sprintf(buf, "%.*s%s%s", (int)(at - json), json, to, at + strlen(from));
    rc = pn_cat_manifest_parse(buf, m, err, 256);
    free(buf);
    return rc;
}

static int files_for(const pn_cat_model *model, unsigned units, pn_cat_model *scratch)
{
    pn_cat_model_for_units(model, units, scratch);
    return scratch->n_files;
}

static void test_unit_types(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    pn_cat_model *need = calloc(1, sizeof(*need));
    char err[256];
    char *fx = slurp(FX "catalog_unit_types.json", NULL);
    const char *tag = "\"unit_types\": [\n      \"p150\"\n     ]";

    printf("unit_types:\n");
    CHECK(pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, err);
    const pn_cat_model *o = &m->models[0];
    CHECK(o->files[0].unit_types == 0 && o->files[1].unit_types == PN_CAT_UNIT_P150 &&
          o->files[2].unit_types == PN_CAT_UNIT_P150, "weights untagged, extras p150");
    CHECK(files_for(o, PN_CAT_UNIT_K80_GPU, need) == 1 &&
          strcmp(need->files[0].filename, "orn-mini-Q8_0.gguf") == 0, "k80-gpu: the GGUF only");
    CHECK(files_for(o, PN_CAT_UNIT_CPU, need) == 1, "cpu: the GGUF only");
    CHECK(files_for(o, PN_CAT_UNIT_P150, need) == 3, "p150: GGUF + both .fttw");
    CHECK(files_for(o, PN_CAT_UNITS_ALL, need) == 3, "all units: every file");
    CHECK(parse_swapped(fx, "\"p150\"\n     ]", "\"p151\"\n     ]", m, err) == -1 &&
          strstr(err, "unit_types"), "unknown unit type refused");
    CHECK(parse_swapped(fx, tag, "\"unit_types\": \"p150\"", m, err) == -1 &&
          strstr(err, "non-empty array"), "unit_types not an array refused");
    CHECK(parse_swapped(fx, tag, "\"unit_types\": []", m, err) == -1 &&
          strstr(err, "non-empty array"), "empty unit_types refused");
    CHECK(parse_swapped(fx, "\"role\": \"weights\",",
                        "\"role\": \"weights\", \"unit_types\": [\"p150\"],", m, err) == -1 &&
          strstr(err, "exactly one weights file"),
          "the only weights tagged p150: its k80-gpu / cpu profiles have none, refused");
    CHECK(parse_swapped(fx, "\"k80-gpu\"\n     ]", "\"k80-gpu\", \"p150\"\n     ]", m, err) == -1 &&
          strstr(err, "exactly one weights file"), "two weights files for p150 refused");
    CHECK(parse_swapped(fx, "\"unit_type\": \"p150\"", "\"unit_type\": \"cpu\"", m, err) == -1 &&
          strstr(err, "no unit type"), "a tag no profile uses refused");
    CHECK(pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, err);
    o = pn_cat_find_model(m, "q36-mini-q8");
    CHECK(o && files_for(o, PN_CAT_UNIT_K80_GPU, need) == 1 &&
          strcmp(pn_cat_weights_file(need)->filename, "q36-mini-Q8_0.gguf") == 0,
          "per-unit weights, k80-gpu: the K80 GGUF only");
    CHECK(o && files_for(o, PN_CAT_UNIT_P150, need) == 3 &&
          strcmp(pn_cat_weights_file(need)->filename, "q36-mini-Q8_0.meta.gguf") == 0 &&
          strcmp(need->files[1].filename, "q36-mini-Q8_0.meta.moe_bfp6.fttw") == 0 &&
          strcmp(need->files[2].filename, "q36-mini-Q8_0.meta.moe_bfp6.mtp.fttw") == 0,
          "per-unit weights, p150: the metadata GGUF (its weights) + both .fttw, no K80 GGUF");
    free(fx);

    /* The shipped catalog: a K80 Ornith install skips the TT-only .fttw files. */
    fx = slurp("catalog/catalog.json", NULL);
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    o = pn_cat_find_model(m, "ornith-1.5-9b-q8");
    const pn_cat_profile *k80 = o ? pn_cat_find_profile(o, "k80-one") : NULL;
    const pn_cat_profile *tt = o ? pn_cat_find_profile(o, "p150-one") : NULL;
    CHECK(k80 && tt, "Ornith k80-one + p150-one");
    if (k80 && tt) {
        CHECK(files_for(o, pn_cat_unit_type_bit(k80->hardware.unit_type), need) == 1 &&
              strcmp(need->files[0].filename, "Ornith-1.5-9B-Q8_0.gguf") == 0,
              "Ornith k80-one installs the GGUF only");
        CHECK(files_for(o, pn_cat_unit_type_bit(tt->hardware.unit_type), need) == 3,
              "Ornith p150-one installs the GGUF + both .fttw");
    }
    /* Qwen3.6 Q8_0: a p150 install gets the three TT files, never the 37.8 GB K80 GGUF;
     * a K80 install gets that GGUF only. */
    o = pn_cat_find_model(m, "qwen3.6-35b-a3b-q8");
    k80 = o ? pn_cat_find_profile(o, "k80-two-boards") : NULL;
    tt = o ? pn_cat_find_profile(o, "p150-one") : NULL;
    CHECK(k80 && tt, "Qwen3.6 Q8_0 k80-two-boards + p150-one");
    if (k80 && tt) {
        CHECK(files_for(o, pn_cat_unit_type_bit(k80->hardware.unit_type), need) == 1 &&
              strcmp(need->files[0].filename, "Qwen3.6-35B-A3B-Q8_0.gguf") == 0 &&
              strcmp(need->files[0].role, "weights") == 0,
              "Qwen3.6 k80-two-boards installs (and loads) the K80 GGUF only");
        CHECK(files_for(o, pn_cat_unit_type_bit(tt->hardware.unit_type), need) == 3 &&
              strcmp(pn_cat_weights_file(need)->filename,
                     "Qwen_Qwen3.6-35B-A3B-Q8_0.meta.gguf") == 0 &&
              strcmp(need->files[1].filename,
                     "Qwen_Qwen3.6-35B-A3B-Q8_0.meta.moe_bfp6.fttw") == 0 &&
              strcmp(need->files[2].filename,
                     "Qwen_Qwen3.6-35B-A3B-Q8_0.meta.moe_bfp6.mtp.fttw") == 0,
              "Qwen3.6 p150-one installs the metadata GGUF (loaded) + trunk + MTP .fttw only");
        CHECK(tt->ctx_cap == 36864 && tt->options.present &&
              strcmp(tt->options.kv_type, "bf16") == 0 && tt->options.mem_kv_per_token == 22528,
              "Qwen3.6 p150-one: 36,864 tokens, bf16 KV, 22,528 B a token");
    }
    /* Qwen3.8 Q8_0: a K80 install gets the unmodified 29 GB GGUF only; a p150 install never
     * does. */
    o = pn_cat_find_model(m, "qwen3.8-27b-q8");
    k80 = o ? pn_cat_find_profile(o, "k80-two-boards") : NULL;
    tt = o ? pn_cat_find_profile(o, "p150-one") : NULL;
    CHECK(k80 && tt, "Qwen3.8 k80-two-boards + p150-one");
    if (k80 && tt) {
        CHECK(files_for(o, pn_cat_unit_type_bit(k80->hardware.unit_type), need) == 1 &&
              strcmp(need->files[0].filename, "Qwen3.8-27B-Q8_0.gguf") == 0 &&
              strcmp(need->files[0].role, "weights") == 0 &&
              need->files[0].size == 29047086048ull,
              "Qwen3.8 k80-two-boards installs (and loads) the K80 GGUF only");
        CHECK(files_for(o, pn_cat_unit_type_bit(tt->hardware.unit_type), need) == 3 &&
              strcmp(pn_cat_weights_file(need)->filename, "Qwen3.8-27B-Q8_0.meta.gguf") == 0,
              "Qwen3.8 p150-one still installs the metadata GGUF + trunk + MTP .fttw only");
        CHECK(k80->ctx_cap == 32768 && k80->max_sessions == 1 && k80->mtp &&
              k80->mtp_drafts == 0 && strcmp(k80->options.kv_type, "q4") == 0,
              "Qwen3.8 k80-two-boards: 32,768 tokens, one user, Q4 KV, MTP (adaptive depth)");
    }
    free(fx);
    free(need);
    free(m);
}

/* A p150 profile's KV type and MTP draft count (options.kv_type = a PN_TT_KV_TYPE value,
 * load.mtp_drafts): Qwen3.8 p150-one is K8V4 + MTP k3 + its MTP head file; the fields are
 * refused off a p150 and out of range. A box built before them refuses the whole catalog on
 * the kv_type and keeps the version it accepted (catalog.c). */
static void test_tt_profile_fields(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    pn_cat_model *need = calloc(1, sizeof(*need));
    char err[256];
    char *fx = slurp("catalog/catalog.json", NULL);
    const char *k3 = "\"mtp\": true,\n            \"mtp_drafts\": 3";

    printf("tt_profile_fields:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    const pn_cat_model *o = pn_cat_find_model(m, "qwen3.8-27b-q8");
    const pn_cat_profile *k8v4 = o ? pn_cat_find_profile(o, "p150-one") : NULL;
    const pn_cat_profile *bf16 = o ? pn_cat_find_profile(o, "p150-one-bf16") : NULL;
    CHECK(k8v4 && bf16, "Qwen3.8 p150-one + p150-one-bf16");
    if (k8v4 && bf16) {
        CHECK(k8v4->rank < bf16->rank && k8v4->ctx_cap == 30720 && k8v4->mtp &&
              k8v4->mtp_drafts == 3 && strcmp(k8v4->options.kv_type, "k8v4") == 0 &&
              k8v4->options.mem_kv_per_token == 17u * 1664u,
              "Qwen3.8 p150-one (rank 1): 30,720 tokens, MTP k3, K8V4 KV (17 x 1,664 B a token: "
              "16 layers + the MTP head's)");
        CHECK(bf16->ctx_cap == 30720 && !bf16->mtp && bf16->mtp_drafts == 0 &&
              strcmp(bf16->options.kv_type, "bf16") == 0,
              "Qwen3.8 p150-one-bf16 (rank 2): 30,720 tokens, MTP off, bf16 KV");
        /* Measured (p150, 2026-11-13, K8V4 + k1 serve census): "reserve: prefix checkpoint —
         * 31.592 GiB used of 31.875 GiB", taken at the high end of its 3-decimal rounding. */
        CHECK(pn_load_option_need(&k8v4->options, 30720, 1) ==
                  (uint64_t)(31.5925 * 1073741824.0),
              "K8V4 + MTP k1 + checkpoint at 30,720: the measured card use (31.592 GiB)");
        /* MTP k3 (4 verify rows), measured 2026-11-26 on main's fit policy: "DRAM after prefill
         * checkpoint — 30.642 GiB used of 31.875 GiB", fullest bank 68 MiB free. The profile's
         * request covers it. */
        CHECK(pn_load_option_need(&k8v4->options, 30720, 1) >=
                  (uint64_t)(30.6425 * 1073741824.0),
              "K8V4 + MTP k3 + checkpoint at 30,720 (30.642 GiB measured) is within the request");
        CHECK(files_for(o, PN_CAT_UNIT_P150, need) == 3 &&
              strcmp(pn_cat_weights_file(need)->filename, "Qwen3.8-27B-Q8_0.meta.gguf") == 0 &&
              strcmp(need->files[2].filename, "Qwen3.8-27B-Q8_0.meta.bfp8.mtp.fttw") == 0,
              "Qwen3.8 p150 installs the metadata GGUF + trunk + MTP head .fttw");
    }
    CHECK(pn_cat_kv_type_allowed("p150", "k8v4") && pn_cat_kv_type_allowed("p150", "bfp4") &&
          pn_cat_kv_type_allowed("p150", "k16v8") && pn_cat_kv_type_allowed("p150", "bf16") &&
          pn_cat_kv_type_allowed("k80-gpu", "q4") && pn_cat_kv_type_allowed("cpu", "fp32"),
          "TT KV types on a p150, q4 / fp32 / bf16 anywhere");
    CHECK(!pn_cat_kv_type_allowed("k80-gpu", "k8v4") && !pn_cat_kv_type_allowed("cpu", "bfp8") &&
          !pn_cat_kv_type_allowed("p150", "k8v8") && !pn_cat_kv_type_allowed("p150", "") &&
          !pn_cat_kv_type_allowed("p150", NULL),
          "no TT KV type off a p150; unknown names refused");
    CHECK(parse_swapped(fx, "\"kv_type\": \"k8v4\"", "\"kv_type\": \"k8v5\"", m, err) == -1 &&
          strstr(err, "kv_type"), "an unknown p150 kv_type refuses the catalog");
    CHECK(parse_swapped(fx, "\"kv_type\": \"q4\"", "\"kv_type\": \"k8v4\"", m, err) == -1 &&
          strstr(err, "k80-pair") && strstr(err, "kv_type"), "k8v4 on a K80 profile refused");
    CHECK(parse_swapped(fx, k3, "\"mtp\": true,\n            \"mtp_drafts\": 16", m, err) == -1 &&
          strstr(err, "mtp_drafts"), "mtp_drafts 16 refused");
    CHECK(parse_swapped(fx, k3, "\"mtp\": true,\n            \"mtp_drafts\": -1", m, err) == -1 &&
          strstr(err, "mtp_drafts"), "mtp_drafts -1 refused");
    CHECK(parse_swapped(fx, k3, "\"mtp\": false,\n            \"mtp_drafts\": 1", m, err) == -1 &&
          strstr(err, "mtp_drafts"), "mtp_drafts with mtp false refused");
    CHECK(parse_swapped(fx, "\"reasoning_budget\": 2000,\n            \"mtp\": true",
                        "\"reasoning_budget\": 2000,\n            \"mtp\": true, \"mtp_drafts\": 1",
                        m, err) == -1 && strstr(err, "k80-pair") && strstr(err, "mtp_drafts"),
          "mtp_drafts on a K80 profile refused");
    CHECK(parse_swapped(fx, k3, "\"mtp\": true,\n            \"mtp_drafts\": 1", m, err) == 0,
          "mtp_drafts 1 parses");
    free(fx);
    free(need);
    free(m);
}

/* files[].ingot: an optional compressed download of a file, checked like the
 * file's own fields; repo and revision default to the file's; absent = no .ingot. */
static void test_ingot_fields(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256], url[512];
    char *fx = slurp(FX "catalog_v1.json", NULL);
    const char *at = "\"filename\": \"big-two-gpu.gguf\",";
    const char *sha = "\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"";
    char to[1024];

    printf("ingot_fields:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0 &&
          !m->models[0].files[0].ingot.present &&
          pn_cat_ingot_url(NULL, &m->models[0].files[0], url, sizeof(url)) == -1,
          "absent: no .ingot, no ingot URL");
    snprintf(to, sizeof(to), "%s \"ingot\": { \"filename\": \"big-two-gpu.gguf.ingot\", "
             "\"size\": 700 },", at);
    CHECK(parse_swapped(fx, at, to, m, err) == 0, err);
    const pn_cat_ingot *g = &m->models[0].files[0].ingot;
    CHECK(g->present && strcmp(g->filename, "big-two-gpu.gguf.ingot") == 0 && g->size == 700 &&
          strcmp(g->hf_repo, "teamide/test-fixtures") == 0 &&
          strcmp(g->revision, "0123456789abcdef0123456789abcdef01234567") == 0 &&
          g->base_sha256[0] == '\0' && m->models[0].files[0].size == 1000,
          "minimal: repo + revision default to the file's; the file keeps its size");
    CHECK(pn_cat_ingot_url("http://h", &m->models[0].files[0], url, sizeof(url)) == 0 &&
          strcmp(url, "http://h/teamide/test-fixtures/resolve/"
                      "0123456789abcdef0123456789abcdef01234567/big-two-gpu.gguf.ingot") == 0,
          "ingot URL");
    snprintf(to, sizeof(to), "%s \"ingot\": { \"filename\": \"d.ingot\", \"size\": 9, "
             "\"hf_repo\": \"TeamIDE/deltas\", \"revision\": "
             "\"fedcba9876543210fedcba9876543210fedcba98\", \"base_sha256\": %s },", at, sha);
    CHECK(parse_swapped(fx, at, to, m, err) == 0, err);
    CHECK(strcmp(g->hf_repo, "TeamIDE/deltas") == 0 && strncmp(g->revision, "fedcba", 6) == 0 &&
          strncmp(g->base_sha256, "0123456789abcdef", 16) == 0 && strlen(g->base_sha256) == 64,
          "full: own repo, revision, base_sha256");
    const char *bad[] = {
        "\"ingot\": 5,",
        "\"ingot\": { \"size\": 700 },",
        "\"ingot\": { \"filename\": \"../x.ingot\", \"size\": 700 },",
        "\"ingot\": { \"filename\": \".x.ingot\", \"size\": 700 },",
        "\"ingot\": { \"filename\": \"x.ingot\" },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 0 },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 2e12 },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"hf_repo\": \"someone/else\" },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"hf_repo\": \"teamide/a/b\" },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"revision\": \"main\" },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"revision\": \"0123\" },",
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"base_sha256\": \"abc\" },",
        ("\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"base_sha256\": "
         "\"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef\" },"),
        "\"ingot\": { \"filename\": \"x.ingot\", \"size\": 7, \"base_sha256\": \"\" },",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        snprintf(to, sizeof(to), "%s %s", at, bad[i]);
        CHECK(parse_swapped(fx, at, to, m, err) == -1 && strstr(err, "model "), bad[i]);
    }
    free(fx);
    free(m);
}

/* load.reasoning_reserve (reasoning_budget.h): absent = 0 (the serve default), a
 * value lands on the profile, a negative one refuses the catalog. */
static void test_reasoning_reserve(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp("catalog/catalog.json", NULL);
    const char *from = "\"reasoning_budget\": 2000,\n            \"mtp\": true";

    printf("reasoning_reserve:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    const pn_cat_model *q = pn_cat_find_model(m, "qwen3.6-35b-a3b-q3km");
    const pn_cat_profile *p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(p && p->reasoning_budget == 2000 && p->reasoning_reserve == 0,
          "absent reasoning_reserve = 0 (serve default)");
    CHECK(parse_swapped(fx, from, "\"reasoning_budget\": 5120, \"reasoning_reserve\": 3072,\n"
                                  "            \"mtp\": true", m, err) == 0,
          "reasoning_reserve 3072 parses");
    q = pn_cat_find_model(m, "qwen3.6-35b-a3b-q3km");
    p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(p && p->reasoning_budget == 5120 && p->reasoning_reserve == 3072,
          "reasoning_reserve lands on the profile");
    CHECK(parse_swapped(fx, from, "\"reasoning_budget\": 2000, \"reasoning_reserve\": -1,\n"
                                  "            \"mtp\": true", m, err) == -1 &&
          strstr(err, "load values"), "a negative reasoning_reserve refuses the catalog");
    free(fx);
    free(m);
}

/* load.stage_role (the k80-stage layout): stage / dit land on the profile, absent = "", anything else refuses. */
static void test_stage_role(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp("catalog/catalog.json", NULL);
    const char *from = "\"reasoning_budget\": 2000,\n            \"mtp\": true";

    printf("stage_role:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    const pn_cat_model *q = pn_cat_find_model(m, "qwen3.6-35b-a3b-q3km");
    const pn_cat_profile *p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(p && p->stage_role[0] == '\0', "absent stage_role = the whole model");
    CHECK(parse_swapped(fx, from, "\"reasoning_budget\": 2000, \"stage_role\": \"dit\",\n            \"mtp\": true", m,
                        err) == 0, "stage_role dit parses");
    q = pn_cat_find_model(m, "qwen3.6-35b-a3b-q3km");
    p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(p && strcmp(p->stage_role, "dit") == 0, "stage_role lands on the profile");
    CHECK(parse_swapped(fx, from, "\"reasoning_budget\": 2000, \"stage_role\": \"vae\",\n            \"mtp\": true", m,
                        err) == -1 && strstr(err, "stage_role"), "another stage_role refuses the catalog");
    free(fx);
    free(m);
}

/* A transcription model's profiles ship with RTF p50 / p95 and WER clean / other in place of the chat
 * numbers (decode tok/s, TTFT, context window): those alone are refused, RTF + WER parse and land on the
 * profile, p95 below p50 or a missing WER is refused. Chat models keep their rule (the fixture). */
/* hardware.share_die: one die, and a memory bound that makes the model small. */
static void test_share_die(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp(FX "catalog_v1.json", NULL);
    const char *hw = "\"count\": 2,\n      \"same_card\": true,\n      \"min_mem_per_unit\": 10000000000,";

    printf("share_die:\n");
    CHECK(fx && strstr(fx, hw), "fixture: the k80-pair hardware block");
    CHECK(fx && parse_swapped(fx, hw, "\"count\": 1, \"share_die\": true, \"min_mem_per_unit\": 1500000000,", m, err) == 0,
          "one die, 1.5 GB: parses");
    const pn_cat_model *q = pn_cat_find_model(m, "big-two-gpu");
    const pn_cat_profile *p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(p && p->hardware.share_die && p->hardware.count == 1, "the flag lands on the profile");
    CHECK(fx && parse_swapped(fx, hw, "\"count\": 1, \"min_mem_per_unit\": 1500000000,", m, err) == 0 &&
              !pn_cat_find_profile(pn_cat_find_model(m, "big-two-gpu"), "k80-pair")->hardware.share_die,
          "off unless asked");
    CHECK(fx && parse_swapped(fx, hw, "\"count\": 2, \"share_die\": true, \"min_mem_per_unit\": 1500000000,", m, err) == -1 &&
              strstr(err, "share_die"), "two dies refused");
    CHECK(fx && parse_swapped(fx, hw, "\"count\": 1, \"share_die\": true, \"min_mem_per_unit\": 3000000000,", m, err) == -1 &&
              strstr(err, "share_die"), "3 GB is not small: refused");
    CHECK(fx && parse_swapped(fx, hw, "\"count\": 1, \"share_die\": true,", m, err) == -1,
          "no memory figure refused");
    free(fx);
    free(m);
}

static void test_transcription_measured(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp(FX "catalog_v1.json", NULL);
    const char *chat = "\"capabilities\": [\n    \"chat\"\n   ]";
    const char *meas = "\"measured\": {\n      \"decode_tok_s\": {\n       \"8k\": 10.0,\n       \"14k\": 9.0,\n"
                       "       \"32k\": 0\n      },\n      \"ttft\": {\n       \"prompt_tokens\": 8000,\n"
                       "       \"seconds\": 30.0\n      },\n      \"context_window\": 8192\n     }";
    char *at = fx ? strstr(fx, chat) : NULL, *asr = NULL;

    printf("transcription measured:\n");
    if (at && (asr = malloc(strlen(fx) + 64)))
        sprintf(asr, "%.*s\"capabilities\": [\"transcription\"]%s", (int)(at - fx), fx, at + strlen(chat));
    CHECK(asr && strstr(asr, meas), "fixture: a chat model made a transcription one");
    CHECK(asr && pn_cat_manifest_parse(asr, m, err, sizeof(err)) == -1 && strstr(err, "rtf.p50"),
          "chat numbers alone refuse a transcription profile");
    CHECK(asr && parse_swapped(asr, meas, "\"measured\": {\"rtf\": {\"p50\": 0.43, \"p95\": 0.68}, "
                                          "\"wer\": {\"clean\": 1.6, \"other\": 3.6}}", m, err) == 0,
          "RTF + WER parse");
    const pn_cat_model *q = pn_cat_find_model(m, "big-two-gpu");
    const pn_cat_profile *p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(q && pn_cat_model_has_capability(q, "transcription") && p && p->measured.rtf_p50 == 0.43 &&
          p->measured.rtf_p95 == 0.68 && p->measured.wer_clean == 1.6 && p->measured.wer_other == 3.6,
          "RTF + WER land on the profile");
    CHECK(asr && parse_swapped(asr, meas, "\"measured\": {\"rtf\": {\"p50\": 0.7, \"p95\": 0.5}, "
                                          "\"wer\": {\"clean\": 1.6, \"other\": 3.6}}", m, err) == -1,
          "p95 below p50 is refused");
    CHECK(asr && parse_swapped(asr, meas, "\"measured\": {\"rtf\": {\"p50\": 0.4, \"p95\": 0.5}}", m, err) == -1,
          "a missing WER is refused");
    {   /* the shipped entry */
        char *real = slurp("catalog/catalog.json", NULL);
        const pn_cat_model *a = real && pn_cat_manifest_parse(real, m, err, sizeof(err)) == 0
                                    ? pn_cat_find_model(m, "qwen3-asr-1.7b") : NULL;
        const pn_cat_profile *mp = a ? pn_cat_find_profile(a, "mac-cpu-bf16") : NULL;
        CHECK(a && pn_cat_model_has_capability(a, "transcription") && a->n_files == 1 && a->files[0].ingot.present &&
                  a->files[0].ingot.keep && mp && mp->measured.rtf_p95 > 0 && mp->measured.wer_other > 0 &&
                  pn_load_option_need(&mp->options, mp->ctx_cap, 1) > 7000000000ull,
              "catalog.json: qwen3-asr-1.7b, a kept .ingot, mac-cpu-bf16 with RTF, WER and its memory need");
        const pn_cat_profile *gp = a ? pn_cat_find_profile(a, "mac-metal-bf16") : NULL;
        CHECK(gp && mp && strcmp(gp->hardware.unit_type, "mac-cpu") == 0 && gp->rank < mp->rank &&
                  gp->measured.rtf_p95 > 0 && gp->measured.rtf_p95 < mp->measured.rtf_p95 && gp->measured.wer_other > 0 &&
                  pn_load_option_need(&gp->options, gp->ctx_cap, 1) > pn_load_option_need(&mp->options, mp->ctx_cap, 1),
              "catalog.json: mac-metal-bf16 on the mac-cpu unit, ranked before mac-cpu-bf16, faster, a little more memory");
        const pn_cat_profile *kp = a ? pn_cat_find_profile(a, "k80-bf16") : NULL;
        uint64_t kneed = kp ? pn_load_option_need(&kp->options, kp->ctx_cap, 1) : 0;
        CHECK(kp && strcmp(kp->hardware.unit_type, "k80-gpu") == 0 && kp->hardware.count == 1 &&
                  kp->measured.rtf_p95 > 0 && kp->measured.wer_other > 0 && kneed > 5900000000ull &&
                  kneed <= kp->hardware.min_mem_per_unit && kneed < 12000000000ull,
              "catalog.json: k80-bf16 on one die, its need at ctx_cap measured and under a die");
        free(real);
    }
    free(asr);
    free(fx);
    free(m);
}

/* A speech (text to voice) model's profiles ship RTF p50 / p95 and wer.clean (its audio read back by Qwen3-ASR); wer.other
 * is not asked. The chat numbers alone, a p95 below p50 or a missing wer.clean are refused. */
static void test_speech_measured(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp(FX "catalog_v1.json", NULL);
    const char *chat = "\"capabilities\": [\n    \"chat\"\n   ]";
    const char *meas = "\"measured\": {\n      \"decode_tok_s\": {\n       \"8k\": 10.0,\n       \"14k\": 9.0,\n"
                       "       \"32k\": 0\n      },\n      \"ttft\": {\n       \"prompt_tokens\": 8000,\n"
                       "       \"seconds\": 30.0\n      },\n      \"context_window\": 8192\n     }";
    char *at = fx ? strstr(fx, chat) : NULL, *sp = NULL;

    printf("speech measured:\n");
    if (at && (sp = malloc(strlen(fx) + 64)))
        sprintf(sp, "%.*s\"capabilities\": [\"speech\"]%s", (int)(at - fx), fx, at + strlen(chat));
    CHECK(sp && strstr(sp, meas), "fixture: a chat model made a speech one");
    CHECK(sp && pn_cat_manifest_parse(sp, m, err, sizeof(err)) == -1 && strstr(err, "rtf.p50"),
          "chat numbers alone refuse a speech profile");
    CHECK(sp && parse_swapped(sp, meas, "\"measured\": {\"rtf\": {\"p50\": 0.2, \"p95\": 0.3}, \"wer\": {\"clean\": 2.1}}", m, err) == 0,
          "RTF + wer.clean parse (no wer.other)");
    const pn_cat_model *q = pn_cat_find_model(m, "big-two-gpu");
    const pn_cat_profile *p = q ? pn_cat_find_profile(q, "k80-pair") : NULL;
    CHECK(q && pn_cat_model_has_capability(q, "speech") && p && p->measured.rtf_p50 == 0.2 && p->measured.rtf_p95 == 0.3 &&
              p->measured.wer_clean == 2.1 && p->measured.wer_other == 0,
          "the speech numbers land on the profile");
    CHECK(sp && parse_swapped(sp, meas, "\"measured\": {\"rtf\": {\"p50\": 0.4, \"p95\": 0.3}, \"wer\": {\"clean\": 2.1}}", m, err) == -1,
          "p95 below p50 is refused");
    CHECK(sp && parse_swapped(sp, meas, "\"measured\": {\"rtf\": {\"p50\": 0.2, \"p95\": 0.3}}", m, err) == -1 &&
              strstr(err, "wer.clean"),
          "a missing wer.clean is refused");
    {   /* the shipped entry */
        char *real = slurp("catalog/catalog.json", NULL);
        const pn_cat_model *k = real && pn_cat_manifest_parse(real, m, err, sizeof(err)) == 0
                                    ? pn_cat_find_model(m, "kokoro-82m") : NULL;
        const pn_cat_profile *mp = k ? pn_cat_find_profile(k, "mac-cpu-f32") : NULL;
        CHECK(k && pn_cat_model_has_capability(k, "speech") && k->n_files == 1 && k->files[0].ingot.present &&
                  k->files[0].ingot.keep && k->files[0].size == 384897408 && mp && mp->measured.rtf_p50 > 0 &&
                  mp->measured.rtf_p95 >= mp->measured.rtf_p50 && mp->measured.wer_clean > 0 &&
                  pn_load_option_need(&mp->options, mp->ctx_cap, 1) >= 1000000000ull,
              "catalog.json: kokoro-82m, a kept .ingot, mac-cpu-f32 with RTF, WER and its memory need");
        const pn_cat_profile *kp = k ? pn_cat_find_profile(k, "k80-f32") : NULL;
        const pn_cat_model *vp = k ? pn_cat_find_model(m, "voice-pair") : NULL;
        CHECK(kp && kp->hardware.share_die && kp->measured.rtf_p50 > 0 && kp->measured.rtf_p95 >= kp->measured.rtf_p50 &&
                  kp->measured.wer_clean > 0, "catalog.json: kokoro-82m k80-f32 shares a die, with its K80 RTF and WER");
        CHECK(kp && kp->max_sessions == 4 && kp->options.sessions_max == 4 &&
                  pn_load_option_need(&kp->options, kp->ctx_cap, 4) == pn_load_option_need(&kp->options, kp->ctx_cap, 1),
              "catalog.json: kokoro-82m k80-f32 serves 4 talk-back users at once, no memory per extra user");
        const pn_cat_model *asr = pn_cat_find_model(m, "qwen3-asr-1.7b");
        const pn_cat_profile *ap = asr ? pn_cat_find_profile(asr, "k80-bf16") : NULL;
        CHECK(ap && ap->max_sessions == 2 && ap->options.sessions_max == 4 &&
                  pn_load_option_need(&ap->options, ap->options.ctx_max, 2) <= ap->hardware.min_mem_per_unit &&
                  pn_load_option_need(&ap->options, ap->options.ctx_max, 4) > ap->hardware.min_mem_per_unit,
              "catalog.json: qwen3-asr-1.7b k80-bf16 takes 2 dictations by default (its die bound covers both at the "
              "full context), up to 4 (needing more)");
        CHECK(vp && vp->n_members == 2 && strcmp(vp->members[0].model, "qwen3-asr-1.7b") == 0 &&
                  strcmp(vp->members[1].model, "kokoro-82m") == 0 && pn_cat_model_has_capability(vp, "transcription") &&
                  pn_cat_model_has_capability(vp, "speech"), "catalog.json: voice-pair = Qwen3-ASR then Kokoro on one die");
        CHECK(real && parse_swapped(real, "\"ctx_max\": 2048,", "\"ctx_max\": 4096,", m, err) == -1 &&
                  strstr(err, "kv_per_token"), "a zero kv_per_token needs ctx_min = ctx_max");
        free(real);
    }
    free(sp);
    free(fx);
    free(m);
}

/* A bundle (kind "bundle"): members of the manifest that load on one die. */
static void test_bundle(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp(FX "catalog_bundle.json", NULL);

    printf("bundle:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, err);
    const pn_cat_model *b = pn_cat_find_model(m, "voice-pair");
    const pn_cat_profile *p = b && b->n_profiles == 1 ? &b->profiles[0] : NULL;
    CHECK(b && b->n_members == 2 && strcmp(b->members[0].model, "qwen3-asr-1.7b") == 0 &&
              strcmp(b->members[1].profile, "k80-f32") == 0, "two members, the anchor first");
    CHECK(b && pn_cat_model_has_capability(b, "transcription") && pn_cat_model_has_capability(b, "speech") &&
              b->n_files == 2, "the members' capabilities and both files");
    CHECK(p && strcmp(p->hardware.unit_type, "k80-gpu") == 0 && p->hardware.count == 1 && !p->hardware.share_die &&
              p->hardware.min_mem_per_unit == 5981077504ull + 1500000000ull &&
              p->options.mem_fixed == 5036310528ull + 1200000000ull,
          "one profile: the anchor's on one die, the members' memory added");
    CHECK(fx && parse_swapped(fx, "\"profile\": \"k80-f32\"", "\"profile\": \"k80-nope\"", m, err) == -1 &&
              strstr(err, "members"), "an unknown member profile is refused");
    { char *rv = slurp(FX "catalog_bundle_reversed.json", NULL);
        CHECK(rv && pn_cat_manifest_parse(rv, m, err, sizeof(err)) == -1 && strstr(err, "anchor"),
              "the anchor must come first (a share_die member first is refused)");
        free(rv);
    }
    CHECK(fx && parse_swapped(fx, "\"profile\": \"k80-f32\"", "\"profile\": \"mac-cpu-f32\"", m, err) == -1,
          "members on different unit types are refused");
    CHECK(fx && parse_swapped(fx, "\"min_mem_per_unit\": 5981077504", "\"min_mem_per_unit\": 11000000000", m, err) == -1 &&
              strstr(err, "one die"), "memory above a die is refused");
    free(fx);
    free(m);
}

/* Qwen4's caches on the K80 and options.mem.margin: optional, 0 .. 4 GiB, absent = the
 * default (256 MiB); a profile without it keeps the default. */
static void test_qwen4_kv_and_margin(void)
{
    pn_catalog_manifest *m = calloc(1, sizeof(*m));
    char err[256];
    char *fx = slurp("catalog/catalog.json", NULL);
    const char *margin = "\"kv_per_token\": 3040,\n              \"margin\": 0";

    printf("qwen4_kv_and_margin:\n");
    CHECK(fx && pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    const pn_cat_model *q = pn_cat_find_model(m, "qwen4-35b-a3b");
    const pn_cat_profile *d = q ? pn_cat_find_profile(q, "k80-three-boards") : NULL;
    const pn_cat_profile *w = q ? pn_cat_find_profile(q, "k80-three-boards-1m") : NULL;
    const pn_cat_model *q36 = pn_cat_find_model(m, "qwen3.6-35b-a3b-q8");
    const pn_cat_profile *t = q36 ? pn_cat_find_profile(q36, "k80-two-boards") : NULL;
    CHECK(d && w && strcmp(d->options.kv_type, "f16") == 0 && strcmp(w->options.kv_type, "q8w") == 0 &&
          pn_local_kv_format_of(d->options.kv_type) == PN_KV_FORMAT_F16 &&
          pn_local_kv_format_of(w->options.kv_type) == PN_KV_FORMAT_Q8W,
          "Qwen4: f16 and q8w KV reach the load as their formats");
    CHECK(d && d->options.mem_margin_set && pn_load_option_margin(&d->options) == 0,
          "Qwen4: margin 0");
    CHECK(t && !t->options.mem_margin_set &&
          pn_load_option_margin(&t->options) == PN_LOAD_FIT_MARGIN_BYTES,
          "a profile without mem.margin keeps the default");
    CHECK(parse_swapped(fx, margin, "\"kv_per_token\": 3040,\n              \"margin\": 67108864",
                        m, err) == 0, "margin 64 MiB parses");
    CHECK(parse_swapped(fx, margin, "\"kv_per_token\": 3040,\n              \"margin\": -1",
                        m, err) == -1 && strstr(err, "margin"), "a negative margin refuses the catalog");
    CHECK(parse_swapped(fx, margin, "\"kv_per_token\": 3040,\n              \"margin\": \"0\"",
                        m, err) == -1 && strstr(err, "margin"), "a margin that is not a number refuses");
    CHECK(parse_swapped(fx, margin, "\"kv_per_token\": 3040,\n              \"margin\": 4294967297",
                        m, err) == -1 && strstr(err, "margin"), "a margin over 4 GiB refuses");
    CHECK(parse_swapped(fx, "\"kv_type\": \"q8w\"", "\"kv_type\": \"q8x\"", m, err) == -1 &&
          strstr(err, "kv_type"), "an unknown K80 kv_type refuses the catalog");
    /* files[].ingot.keep: the engram and the weights file are stored coded (the Qwen4 trunk
     * decodes at load); never a delta */
    char to[512];
    CHECK(pn_cat_manifest_parse(fx, m, err, sizeof(err)) == 0, "catalog/catalog.json parses");
    q = pn_cat_find_model(m, "qwen4-35b-a3b");
    CHECK(q && q->n_files == 2 && q->files[1].ingot.present && q->files[1].ingot.keep &&
          q->files[1].ingot.size == 20266162760ull &&
          strcmp(q->files[1].ingot.filename, "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf.ingot") == 0,
          "Qwen4: the engram ships as a kept .ingot");
    CHECK(q && strcmp(q->files[0].role, "weights") == 0 && q->files[0].ingot.present &&
          q->files[0].ingot.keep && q->files[0].ingot.size == 34414186928ull &&
          strcmp(q->files[0].ingot.filename, "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf.ingot") == 0,
          "Qwen4: the trunk (weights file) ships as a kept .ingot");
    snprintf(to, sizeof(to), "\"keep\": true, \"base_sha256\": \"%064d\"", 0);
    CHECK(parse_swapped(fx, "\"keep\": true", to, m, err) == -1 && strstr(err, "keep"),
          "keep on a delta refuses the catalog");
    pn_cat_file f = { .size = 1000 };
    CHECK(pn_cat_file_download_bytes(&f, false) == 1000, "download: no .ingot, the file");
    f.ingot = (pn_cat_ingot){ .present = true, .size = 700 };
    CHECK(pn_cat_file_download_bytes(&f, false) == 700, "download: a smaller .ingot");
    f.ingot.size = 1000;
    CHECK(pn_cat_file_download_bytes(&f, false) == 1000, "download: an .ingot no smaller, the file");
    f.ingot.keep = true;
    CHECK(pn_cat_file_download_bytes(&f, false) == 1000 && (f.ingot.size = 1200) &&
          pn_cat_file_download_bytes(&f, false) == 1200, "download: a kept .ingot, whatever its size");
    f.ingot = (pn_cat_ingot){ .present = true, .size = 90, .base_sha256 = "ab" };
    CHECK(pn_cat_file_download_bytes(&f, false) == 1000 && pn_cat_file_download_bytes(&f, true) == 90,
          "download: a delta only once its base is installed");
    free(fx);
    free(m);
}

/* pn_catalog_check_files (check-catalog, build/tools/catalog_check) on `json` + `sig`
 * with `n` keys; what it printed goes to out / err. */
static int check_files(const char *json, const char *sig, const pn_minisign_pubkey *k, int n,
                       char **out, char **err)
{
    size_t no = 0, ne = 0;
    FILE *fo = open_memstream(out, &no), *fe = open_memstream(err, &ne);
    int rc = pn_catalog_check_files(json, sig, k, n, fo, fe);
    fclose(fo);
    fclose(fe);
    return rc;
}

static void test_check_files(void)
{
    pn_minisign_pubkey k;
    char *out = NULL, *err = NULL;

    printf("check_files:\n");
    lt_make_dir(STATE);
    int nk = test_keys(&k);
    CHECK(check_files(FX "catalog_v2.json", FX "catalog_v2.json.minisig", &k, nk, &out, &err) == 0 &&
          strstr(out, "manifest ok: version 2,") && strstr(out, "signature ok") && !err[0],
          "a signed catalog checks: version and signature");
    free(out), free(err);
    CHECK(check_files(FX "catalog_v2.json", NULL, &k, nk, &out, &err) == 0 && !strstr(out, "signature"),
          "no signature given: the manifest alone");
    free(out), free(err);
    CHECK(check_files(FX "catalog_v2_tampered.json", FX "catalog_v2_tampered.json.minisig", &k, nk, &out,
                      &err) == 1 && strstr(err, "signature refused"),
          "a tampered catalog is refused");
    free(out), free(err);
    CHECK(check_files(FX "catalog_v2.json", FX "catalog_v2.json.minisig", &k, 0, &out, &err) == 1 &&
          strstr(err, "signature refused"),
          "no trusted key: refused");
    free(out), free(err);
    CHECK(check_files(FX "catalog_v2.json", FX "no_such.minisig", &k, nk, &out, &err) == 1 &&
          strstr(err, "cannot read"),
          "a missing signature is refused");
    free(out), free(err);
    FILE *f = fopen(STATE "/bad_catalog.json", "w");
    if (f) {
        fputs("{\"version\": \"x\"}\n", f);
        fclose(f);
    }
    CHECK(check_files(STATE "/bad_catalog.json", NULL, &k, nk, &out, &err) == 1 &&
          strstr(err, "manifest refused") && !out[0],
          "a manifest the box's parser refuses is refused");
    free(out), free(err);
}

int main(void)
{
    test_accept_and_rollback();
    test_reasoning_reserve();
    test_stage_role();
    test_refresh_file_url();
    test_refresh_fallback();
    test_validation();
    test_match();
    test_unit_types();
    test_tt_profile_fields();
    test_ingot_fields();
    test_qwen4_kv_and_margin();
    test_share_die();
    test_bundle();
    test_transcription_measured();
    test_check_files();
    test_speech_measured();
    return lt_report("test_local_catalog");
}
