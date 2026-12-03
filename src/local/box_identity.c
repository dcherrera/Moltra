/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   box_identity.c
 * @brief  Implementation of the box identity key (see box_identity.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "box_identity.h"

#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../../lib/monocypher/monocypher-ed25519.h"
#include "../../lib/monocypher/monocypher.h"
#include "local_file_io.h"
#include "local_random.h"

#define DOMAIN "pantheon-local-identity-v1\n"
#define SEED_BYTES 32
#define MSG_MAX (sizeof(DOMAIN) + PN_BOX_NONCE_HEX + 1 + PN_BOX_ADDR_MAX)

struct pn_box_identity {
    uint8_t         secret[64];
    uint8_t         pub[32];
    pthread_mutex_t lock;
    char            seen[PN_BOX_NONCE_MEMORY][PN_BOX_NONCE_HEX + 1];
    int             next;            /* ring slot to overwrite */
};

static void to_hex(const uint8_t *in, size_t n, char *out)
{
    static const char hex[] = "0123456789abcdef";

    for (size_t i = 0; i < n; i++) {
        out[2 * i] = hex[in[i] >> 4];
        out[2 * i + 1] = hex[in[i] & 15];
    }
    out[2 * n] = '\0';
}

/* Exactly `n` lowercase-or-digit hex chars -> bytes; 0 ok, -1 not. */
static int from_hex(const char *s, size_t n, uint8_t *out)
{
    if (!s || strlen(s) != 2 * n)
        return -1;
    for (size_t i = 0; i < 2 * n; i++)
        if (!isxdigit((unsigned char)s[i]))
            return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned v;
        if (sscanf(s + 2 * i, "%2x", &v) != 1)
            return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

static int addr_ok(const char *addr)
{
    size_t n = addr ? strlen(addr) : 0;

    if (n == 0 || n > PN_BOX_ADDR_MAX)
        return 0;
    for (size_t i = 0; i < n; i++)
        if ((unsigned char)addr[i] < 0x21 || (unsigned char)addr[i] > 0x7e)
            return 0;
    return 1;
}

/* DOMAIN nonce "\n" addr -> msg; the length. The nonce is lowered so the
 * signer and a client agree whatever case the client sent. */
static size_t build_msg(char *msg, const char *nonce_hex, const char *addr)
{
    size_t n = 0;

    memcpy(msg, DOMAIN, sizeof(DOMAIN) - 1);
    n = sizeof(DOMAIN) - 1;
    for (int i = 0; i < PN_BOX_NONCE_HEX; i++)
        msg[n++] = (char)tolower((unsigned char)nonce_hex[i]);
    msg[n++] = '\n';
    memcpy(msg + n, addr, strlen(addr));
    return n + strlen(addr);
}

static int nonce_ok(const char *nonce)
{
    if (!nonce || strlen(nonce) != PN_BOX_NONCE_HEX)
        return 0;
    for (int i = 0; i < PN_BOX_NONCE_HEX; i++)
        if (!isxdigit((unsigned char)nonce[i]))
            return 0;
    return 1;
}

static void derive(pn_box_identity *id, uint8_t seed[SEED_BYTES])
{
    crypto_ed25519_key_pair(id->secret, id->pub, seed);   /* wipes the seed */
}

/* The file is the 32-byte seed as 64 hex chars + newline. */
static int load_seed(const char *path, uint8_t seed[SEED_BYTES])
{
    char *text = NULL;
    int rc = -1;

    if (pn_local_read_file(path, 256, &text, NULL) != 0)
        return -2;
    text[strcspn(text, "\r\n")] = '\0';
    rc = from_hex(text, SEED_BYTES, seed);
    free(text);
    return rc;
}

pn_box_identity *pn_box_identity_open(const char *path)
{
    uint8_t seed[SEED_BYTES];
    char line[2 * SEED_BYTES + 2];
    pn_box_identity *id = calloc(1, sizeof(*id));
    int rc = 0;

    if (!id)
        return NULL;
    pthread_mutex_init(&id->lock, NULL);
    rc = load_seed(path, seed);
    if (rc == 0) {
        if (chmod(path, 0600) != 0)
            goto fail;
    } else if (rc == -2 && errno == ENOENT) {
        if (pn_local_random_bytes(seed, sizeof(seed)) != 0)
            goto fail;
        to_hex(seed, sizeof(seed), line);
        line[2 * SEED_BYTES] = '\n';
        line[2 * SEED_BYTES + 1] = '\0';
        rc = pn_local_write_file_atomic(path, line, strlen(line), 0600);
        crypto_wipe(line, sizeof(line));
        if (rc != 0)
            goto fail;
    } else {
        fprintf(stderr, "local: %s is malformed or unreadable; box identity is OFF\n", path);
        goto fail;
    }
    derive(id, seed);
    return id;
fail:
    crypto_wipe(seed, sizeof(seed));
    pthread_mutex_destroy(&id->lock);
    free(id);
    return NULL;
}

void pn_box_identity_close(pn_box_identity *id)
{
    if (!id)
        return;
    crypto_wipe(id->secret, sizeof(id->secret));
    pthread_mutex_destroy(&id->lock);
    free(id);
}

void pn_box_identity_pub_hex(const pn_box_identity *id, char out[65])
{
    to_hex(id->pub, sizeof(id->pub), out);
}

void pn_box_identity_fingerprint(const pn_box_identity *id, char out[17])
{
    uint8_t h[64];

    crypto_sha512(h, id->pub, sizeof(id->pub));
    to_hex(h, 8, out);
}

/* Remember the nonce; 1 when it was already there. Lock held. */
static int seen_before(pn_box_identity *id, const char *nonce_lower)
{
    for (int i = 0; i < PN_BOX_NONCE_MEMORY; i++)
        if (strcmp(id->seen[i], nonce_lower) == 0)
            return 1;
    memcpy(id->seen[id->next], nonce_lower, PN_BOX_NONCE_HEX + 1);
    id->next = (id->next + 1) % PN_BOX_NONCE_MEMORY;
    return 0;
}

int pn_box_identity_sign(pn_box_identity *id, const char *nonce_hex, const char *addr,
                         char sig_hex[129])
{
    char msg[MSG_MAX], lower[PN_BOX_NONCE_HEX + 1];
    uint8_t sig[64];
    size_t n = 0;
    int dup = 0;

    if (!nonce_ok(nonce_hex) || !addr_ok(addr))
        return PN_BOX_SIGN_BAD_INPUT;
    n = build_msg(msg, nonce_hex, addr);
    memcpy(lower, msg + sizeof(DOMAIN) - 1, PN_BOX_NONCE_HEX);
    lower[PN_BOX_NONCE_HEX] = '\0';
    pthread_mutex_lock(&id->lock);
    dup = seen_before(id, lower);
    pthread_mutex_unlock(&id->lock);
    if (dup)
        return PN_BOX_SIGN_REPLAY;
    crypto_ed25519_sign(sig, id->secret, (const uint8_t *)msg, n);
    to_hex(sig, sizeof(sig), sig_hex);
    return 0;
}

int pn_box_identity_verify(const char *pub_hex, const char *nonce_hex, const char *addr,
                           const char *sig_hex)
{
    char msg[MSG_MAX];
    uint8_t pub[32], sig[64];

    if (!nonce_ok(nonce_hex) || !addr_ok(addr) || from_hex(pub_hex, sizeof(pub), pub) != 0 ||
        from_hex(sig_hex, sizeof(sig), sig) != 0)
        return 0;
    return crypto_ed25519_check(sig, pub, (const uint8_t *)msg,
                                build_msg(msg, nonce_hex, addr)) == 0;
}
