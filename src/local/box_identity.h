/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   box_identity.h
 * @brief  The box's identity key: an Ed25519 keypair made once in the state dir
 *         (box_identity.key, 0600, never sent). Its public key is returned at
 *         pairing so a client can pin it; GET /local/identity signs a client
 *         nonce + address with it, proving the box is the paired one.
 *
 *         Signed message: "pantheon-local-identity-v1\n" nonce "\n" addr
 *         (nonce = 32 hex, addr = the address the client dialled).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifndef PN_LOCAL_BOX_IDENTITY_H
#define PN_LOCAL_BOX_IDENTITY_H

#ifdef __cplusplus
extern "C" {
#endif

#define PN_BOX_NONCE_HEX 32   /* nonce length, hex chars */
#define PN_BOX_ADDR_MAX  128  /* longest address, bytes */
#define PN_BOX_NONCE_MEMORY 256 /* recent nonces remembered (replay refusal) */

typedef struct pn_box_identity pn_box_identity;

/** Sign refusals. */
#define PN_BOX_SIGN_BAD_INPUT (-1)
#define PN_BOX_SIGN_REPLAY    (-2)
#define PN_BOX_SIGN_RNG       (-3)

/**
 * Load the identity at `path`, or make one when the file is missing (an older
 * state dir). A present file is forced to 0600.
 * @return the identity, or NULL when the file is malformed or cannot be written
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_box_identity *pn_box_identity_open(const char *path);

void pn_box_identity_close(pn_box_identity *id);

/** The public key as 64 hex chars + NUL. */
void pn_box_identity_pub_hex(const pn_box_identity *id, char out[65]);

/** First 16 hex of SHA-512(public key) + NUL: the mDNS `id`. */
void pn_box_identity_fingerprint(const pn_box_identity *id, char out[17]);

/**
 * Sign (nonce, addr). A nonce already signed (within the last
 * PN_BOX_NONCE_MEMORY) is refused.
 * @return 0 and sig_hex (128 hex + NUL), or a PN_BOX_SIGN_* error
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_box_identity_sign(pn_box_identity *id, const char *nonce_hex, const char *addr,
                         char sig_hex[129]);

/**
 * Check a signature against a pinned public key (the client side; tests).
 * @return 1 valid, 0 not
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_box_identity_verify(const char *pub_hex, const char *nonce_hex, const char *addr,
                           const char *sig_hex);

#ifdef __cplusplus
}
#endif

#endif /* PN_LOCAL_BOX_IDENTITY_H */
