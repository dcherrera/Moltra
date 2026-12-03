/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_local_box_identity.c — the box identity key and signed challenge:
 *   - unit: key made at 0600, reloaded the same, malformed refused, a signature
 *     verifies with the pinned key and not with another box's, not for another
 *     nonce or address, a replayed nonce refused, bad nonce/address refused;
 *   - http: old state dir (keys.json, loaded.json, no identity) gets a key on
 *     start and its files stay byte-identical; pairing returns box_pub; the
 *     challenge needs no key, needs a nonce, refuses a replay, is rate limited.
 */

#include "local_test_support.h"

#include "../src/local/box_identity.h"

#define DIR "build/test_local/box_identity"

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *buf = calloc(1, 1 << 16);

    if (f) {
        size_t n = fread(buf, 1, (1 << 16) - 1, f);
        buf[n] = '\0';
        fclose(f);
    }
    return buf;
}

static void test_unit(void)
{
    const char *nonce = "00112233445566778899aabbccddeeff";
    char pub[65], pub2[65], sig[129], fp[17];
    struct stat sb;

    printf("unit:\n");
    lt_clean_dir(DIR "/u");
    lt_make_dir(DIR "/u");
    pn_box_identity *a = pn_box_identity_open(DIR "/u/a.key");
    CHECK(a != NULL, "made on first open");
    CHECK(stat(DIR "/u/a.key", &sb) == 0 && (sb.st_mode & 0777) == 0600, "key file 0600");
    pn_box_identity_pub_hex(a, pub);
    pn_box_identity_fingerprint(a, fp);
    CHECK(strlen(pub) == 64 && strlen(fp) == 16, "pub 64 hex, fingerprint 16 hex");

    CHECK(pn_box_identity_sign(a, nonce, "box.example:8400", sig) == 0, "signs");
    CHECK(pn_box_identity_verify(pub, nonce, "box.example:8400", sig) == 1,
          "verifies with the pinned key");
    CHECK(pn_box_identity_verify(pub, nonce, "other.example:8400", sig) == 0,
          "not for another address");
    CHECK(pn_box_identity_verify(pub, "ffeeddccbbaa99887766554433221100", "box.example:8400",
                                 sig) == 0, "not for another nonce");
    sig[0] = sig[0] == '0' ? '1' : '0';
    CHECK(pn_box_identity_verify(pub, nonce, "box.example:8400", sig) == 0, "flipped bit fails");

    pn_box_identity *b = pn_box_identity_open(DIR "/u/b.key");
    char sigb[129];
    CHECK(b && pn_box_identity_sign(b, nonce, "box.example:8400", sigb) == 0, "other box signs");
    pn_box_identity_pub_hex(b, pub2);
    CHECK(strcmp(pub, pub2) != 0, "two boxes, two keys");
    CHECK(pn_box_identity_verify(pub, nonce, "box.example:8400", sigb) == 0,
          "a different box's signature fails the pinned key");
    CHECK(pn_box_identity_verify(pub2, nonce, "box.example:8400", sigb) == 1,
          "and verifies under its own");

    CHECK(pn_box_identity_sign(a, nonce, "box.example:8400", sig) == PN_BOX_SIGN_REPLAY,
          "a replayed nonce is refused");
    CHECK(pn_box_identity_sign(a, "zz112233445566778899aabbccddeeff", "x", sig) ==
          PN_BOX_SIGN_BAD_INPUT, "non-hex nonce refused");
    CHECK(pn_box_identity_sign(a, "0011", "x", sig) == PN_BOX_SIGN_BAD_INPUT, "short nonce refused");
    CHECK(pn_box_identity_sign(a, "11112233445566778899aabbccddeeff", "", sig) ==
          PN_BOX_SIGN_BAD_INPUT, "empty address refused");
    CHECK(pn_box_identity_sign(a, "22112233445566778899aabbccddeeff", "a\nb", sig) ==
          PN_BOX_SIGN_BAD_INPUT, "newline in address refused");
    for (int i = 0; i < PN_BOX_NONCE_MEMORY + 8; i++) {
        char n[40];
        snprintf(n, sizeof(n), "%032x", 0x1000 + i);
        pn_box_identity_sign(a, n, "x", sig);
    }
    CHECK(pn_box_identity_sign(a, "00000000000000000000000000001000", "x", sig) == 0,
          "an evicted nonce is forgotten (memory is bounded)");
    CHECK(pn_box_identity_sign(a, "00000000000000000000000000001100", "x", sig) ==
          PN_BOX_SIGN_REPLAY, "a recent nonce is still refused");

    pn_box_identity_close(a);
    pn_box_identity *a2 = pn_box_identity_open(DIR "/u/a.key");
    pn_box_identity_pub_hex(a2, pub2);
    CHECK(strcmp(pub, pub2) == 0, "reload gives the same key");
    pn_box_identity_close(a2);
    pn_box_identity_close(b);

    chmod(DIR "/u/a.key", 0644);
    a2 = pn_box_identity_open(DIR "/u/a.key");
    CHECK(a2 && stat(DIR "/u/a.key", &sb) == 0 && (sb.st_mode & 0777) == 0600,
          "a loose file is tightened to 0600");
    pn_box_identity_close(a2);

    FILE *f = fopen(DIR "/u/bad.key", "w");
    fputs("not a key\n", f);
    fclose(f);
    CHECK(pn_box_identity_open(DIR "/u/bad.key") == NULL, "malformed file refused");
    char *kept = slurp(DIR "/u/bad.key");
    CHECK(strcmp(kept, "not a key\n") == 0, "malformed file left alone, not overwritten");
    free(kept);
}

static void test_http(void)
{
    int port = lt_pick_port(7);
    char port_s[16], *body = NULL;
    const char *nonce = "0123456789abcdef0123456789abcdef";
    char path[256];

    printf("http:\n");
    lt_clean_dir(DIR "/srv");
    lt_make_dir(DIR "/srv");
    lt_make_dir(DIR "/srv/state");
    FILE *f = fopen(DIR "/srv/state/loaded.json", "w");
    fputs("{\"version\":1,\"models\":[]}\n", f);
    fclose(f);
    char *loaded_before = slurp(DIR "/srv/state/loaded.json");
    snprintf(port_s, sizeof(port_s), "%d", port);
    char *argv[] = { "local", "--host", "127.0.0.1", "--port", port_s, "--state-dir",
                     DIR "/srv/state", "--store", DIR "/srv/store", "--no-mdns", "--catalog-url", "",
                     NULL };
    pid_t pid = lt_spawn_local(12, argv, port, DIR "/srv/serve.log");
    CHECK(pid > 0, "server up on a state dir with no identity");
    if (pid <= 0)
        return;
    struct stat sb;
    CHECK(stat(DIR "/srv/state/box_identity.key", &sb) == 0 && (sb.st_mode & 0777) == 0600,
          "identity key made at start, 0600");

    snprintf(path, sizeof(path), "/local/identity?nonce=%s&addr=127.0.0.1:%d", nonce, port);
    int st = lt_http(port, "GET", path, NULL, NULL, &body);
    CHECK(st == 200 && body && strstr(body, "\"pub\"") && strstr(body, "\"sig\""),
          "challenge answers with no key");
    char pub[65] = "", sig[129] = "";
    if (body && strstr(body, "\"pub\":\"") && strstr(body, "\"sig\":\"")) {
        sscanf(strstr(body, "\"pub\":\"") + 7, "%64[0-9a-f]", pub);
        sscanf(strstr(body, "\"sig\":\"") + 7, "%128[0-9a-f]", sig);
    }
    free(body);
    char addr[64];
    snprintf(addr, sizeof(addr), "127.0.0.1:%d", port);
    CHECK(pn_box_identity_verify(pub, nonce, addr, sig) == 1, "the signature verifies");
    CHECK(lt_http(port, "GET", path, NULL, NULL, NULL) == 409, "a replayed nonce -> 409");
    CHECK(lt_http(port, "GET", "/local/identity", NULL, NULL, NULL) == 400, "no nonce -> 400");
    CHECK(lt_http(port, "GET", "/local/identity?nonce=abc&addr=x", NULL, NULL, NULL) == 400,
          "bad nonce -> 400");
    CHECK(lt_http(port, "GET", "/local/identity?nonce=00000000000000000000000000000001", NULL,
                  NULL, NULL) == 400, "no addr -> 400");

    const char *admin = lt_admin_key(port, DIR "/srv/state");
    CHECK(admin != NULL, "pairing still works");
    lt_stop(pid);

    /* A second start keeps the key and leaves keys.json and loaded.json alone. */
    char *keys_before = slurp(DIR "/srv/state/keys.json");
    char *loaded_after = slurp(DIR "/srv/state/loaded.json");
    CHECK(strcmp(loaded_before, loaded_after) == 0, "loaded.json untouched by the first start");
    pid = lt_spawn_local(12, argv, port, DIR "/srv/serve2.log");
    CHECK(pid > 0, "restart");
    if (pid > 0) {
        snprintf(path, sizeof(path), "/local/identity?nonce=%s&addr=%s",
                 "fedcba9876543210fedcba9876543210", addr);
        st = lt_http(port, "GET", path, NULL, NULL, &body);
        char pub2[65] = "";
        if (body && strstr(body, "\"pub\":\"")) sscanf(strstr(body, "\"pub\":\"") + 7, "%64[0-9a-f]", pub2);
        CHECK(st == 200 && strcmp(pub, pub2) == 0, "same identity after a restart");
        free(body);
        lt_stop(pid);
    }
    char *keys_after = slurp(DIR "/srv/state/keys.json");
    CHECK(strcmp(keys_before, keys_after) == 0, "keys.json byte-identical across the restart");
    free(keys_before);
    free(keys_after);
    free(loaded_before);
    free(loaded_after);
}

/* Pairing returns box_pub; the challenge is rate limited. Needs a fresh pair code. */
static void test_pair_and_limit(void)
{
    int port = lt_pick_port(8);
    char port_s[16], *body = NULL, code[16] = "", req[160], path[256];

    printf("pair_and_limit:\n");
    lt_clean_dir(DIR "/p");
    lt_make_dir(DIR "/p");
    snprintf(port_s, sizeof(port_s), "%d", port);
    char *argv[] = { "local", "--host", "127.0.0.1", "--port", port_s, "--state-dir",
                     DIR "/p/state", "--store", DIR "/p/store", "--no-mdns", "--catalog-url", "",
                     NULL };
    pid_t pid = lt_spawn_local(12, argv, port, DIR "/p/serve.log");
    CHECK(pid > 0, "server up");
    if (pid <= 0)
        return;
    FILE *cf = fopen(DIR "/p/state/pair_code", "r");
    if (cf) {
        if (!fgets(code, sizeof(code), cf)) code[0] = '\0';
        fclose(cf);
    }
    code[strcspn(code, "\n")] = '\0';
    snprintf(req, sizeof(req), "{\"code\":\"%s\",\"label\":\"t\"}", code);
    int st = lt_http(port, "POST", "/local/pair", NULL, req, &body);
    CHECK(st == 200 && body && strstr(body, "\"box_pub\":\""), "pairing returns box_pub");
    char pub[65] = "", sig[129] = "";
    if (body && strstr(body, "\"box_pub\":\""))
        sscanf(strstr(body, "\"box_pub\":\"") + 11, "%64[0-9a-f]", pub);
    CHECK(strlen(pub) == 64, "box_pub is 64 hex");
    free(body);

    snprintf(path, sizeof(path), "/local/identity?nonce=%s&addr=h:1", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    st = lt_http(port, "GET", path, NULL, NULL, &body);
    if (body && strstr(body, "\"sig\":\"")) sscanf(strstr(body, "\"sig\":\"") + 7, "%128[0-9a-f]", sig);
    CHECK(st == 200 && pn_box_identity_verify(pub, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "h:1", sig),
          "challenge verifies under the pairing's box_pub");
    free(body);

    int limited = 0;
    for (int i = 0; i < 20; i++) {
        snprintf(path, sizeof(path), "/local/identity?nonce=%032x&addr=h:1", 0x500 + i);
        limited += lt_http(port, "GET", path, NULL, NULL, NULL) == 429;
    }
    CHECK(limited > 0, "a burst of challenges is rate limited (429)");
    lt_stop(pid);
}

int main(void)
{
    test_unit();
    test_http();
    test_pair_and_limit();
    return lt_report("test_local_box_identity");
}
