/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_attnprobe.h
 * @brief  One attention head under a chosen arithmetic: fp64, the fp32 flash form, or the card's ikattn
 *         model with each of its rounding points at bf16, at hi / lo precision, or exact.
 * @status New 2026-12-22 (where the card attention loses routing agreement).
 * @issues None
 * @todo None
 *
 * The card model follows resident_ikattn_compute.c: Qs = Q x scale, S = Qs . K^T + R . B^T accumulated in
 * fp32 and packed, m = max(sink, rowmax S), P = exp(S - m) packed, l and O carried (hi / lo, 2^-17) and
 * merged in fp32, out = O / l. The exp is fp32-accurate there, so libm's expf stands in for it. The output's
 * own rounding is the caller's (the W_o input).
 *
 * A point named in `flags` (KV, IN, S, P) is rounded to bf16 nearest-even, or, with its PN_IK_PROBE_HL_*
 * bit too, to hi + lo (two bf16, about 2^-17 relative), or, with its PN_IK_PROBE_H3_* bit, to three bf16 (about
 * fp32). IN is q, the scale, r, the bias table and the sink.
 * PN_IK_PROBE_SINKX seeds the sum with exp(sink - bf16(sink)), so a rounded sink seed costs nothing.
 * PN_IK_PROBE_LL is the card's form of the hi / lo points (foundry resident_ikattn_compute.c since 2026-12-23): each
 * product of two split values is hi.hi + hi.lo + lo.hi (the lo x lo product, about 2^-18, dropped), a 32-wide chunk's
 * three passes in turn, the max from the scores' hi, P = exp((S hi - m) + S lo), the sum ph + pl. Without it the
 * hi / lo points multiply as their exact sums.
 * PN_IK_PROBE_C3 is the three-piece card form (build 17): every input, S and P as three bf16 (h, m, l: exact fp32);
 * each product of two split values the six pieces above 2^-24 (hh, hm, mh, hl, mm, lh, in that order, a 32-wide chunk
 * at a time as the card's matmuls), each matmul's two 16-term sums formed whole and added to an fp32 accumulator (the
 * MVMUL inner sum, exact, or at B bits with PN_IK_PROBE_FPU(B): every product truncated, or rounded with
 * PN_IK_PROBE_FPU_RNE, to the grid B bits below the block's largest); the max from S h, P = exp(((Sh - m) + Sm) + Sl),
 * the sum ph + pm + pl, the sink's seed exp(sink - h); l and O carried in fp32 (three pieces are exact).
 * With PN_IK_PROBE_C3S the sums are spread (build 17 F1: MVMUL's 16-term sums keep about 11 bits, one product a sum is
 * exact): term i of each dot onto residue i % 16 in fp32 in the card's order, l and O carried per residue, the 16
 * residues reduced in the SFPU's order (four register groups a lane row, then the lane rows).
 *
 */
#ifndef PN_INKLING2_ATTNPROBE_H
#define PN_INKLING2_ATTNPROBE_H

enum {
    PN_IK_PROBE_KV = 1u,         /* K and V */
    PN_IK_PROBE_IN = 2u,         /* q, scale, r, bias table, sink */
    PN_IK_PROBE_S = 4u,          /* scores (and so the max) */
    PN_IK_PROBE_P = 8u,          /* exp(S - m) */
    PN_IK_PROBE_POINTS = 15u,
    PN_IK_PROBE_SINKX = 32u,     /* the sum seeded with exp(sink - seed max) */
    PN_IK_PROBE_CARRY = 64u,     /* l and O carried as hi / lo between steps (the card) */
    PN_IK_PROBE_F64 = 128u,      /* everything in double, the sink one more logit (the reference) */
    PN_IK_PROBE_TREE_DOT = 256u, /* the dots as balanced pairwise trees */
    PN_IK_PROBE_TREE_SUM = 512u, /* the exp-sum and P . V as trees */
    PN_IK_PROBE_BIAS_SEQ = 1024u, /* the bias terms added one by one onto the dot (the --bf16-attn floor's form) */
    PN_IK_PROBE_HL_KV = 2048u,    /* point << 11: that point at hi / lo */
    PN_IK_PROBE_HL_IN = 4096u,
    PN_IK_PROBE_HL_S = 8192u,
    PN_IK_PROBE_HL_P = 16384u,
    PN_IK_PROBE_HILO = 30720u,
    PN_IK_PROBE_H3_KV = 32768u,   /* point << 15: that point as three bf16 */
    PN_IK_PROBE_H3_IN = 65536u,
    PN_IK_PROBE_H3_S = 131072u,
    PN_IK_PROBE_H3_P = 262144u,
    PN_IK_PROBE_H3 = 491520u,
    PN_IK_PROBE_LL = 1048576u,    /* the card's hi / lo products (lo x lo dropped), max from S hi */
    PN_IK_PROBE_C3 = 2097152u,    /* the three-piece card form, the carry fp32 (inkling2_attnprobe.c attend_c3) */
    PN_IK_PROBE_FPU_SHIFT = 22,   /* with C3: bits 22-26 = B, each matmul's 16-term sums at B bits (0: exact) */
    PN_IK_PROBE_FPU_RNE = 134217728u, /* with B: the products rounded to the grid nearest-even, not truncated */
    PN_IK_PROBE_C3S = 268435456u /* with C3: spread sums (one product a 16-term sum, residues reduced on the SFPU) */
};
#define PN_IK_PROBE_FPU(b) ((unsigned)(b) << PN_IK_PROBE_FPU_SHIFT)

/* The shadow probe's variants (inkling2_fwd_dump --shadow), in record order. kind 0: this probe with
 * `flags` and `block`; 1: pn_ik_flash_order order `flags` (the online orders); 2: variant 0's attention with
 * the post-attention path unrounded (the floor's own rounding, measured at the visit); 3: the trajectory's own
 * attention (its set must equal the trajectory's routing: the replayed post path is the forward's). ord0 and ord2-6 are
 * the flash orders' shapes in this probe (bit for bit, test_ik_attn_probe); ord8 is the --bf16-attn floor's form.
 * kind 4: ref64's attention, the FFN depth mix (+ the FFN norm) under PN_IK_MIX_* `flags` (only the mix moves);
 * kind 5: fixcard's attention (the card's) and the mix under `flags` (the card stream at the router); kind 6: c3s's
 * attention (the three-piece card form, build 17) and the mix under `flags`. kind 7 (with --replay): ref64's attention,
 * then the card itself under PN_IK_RP_* `flags` (the mix there, the router there, or both); its record's three error
 * slots hold the mix output's elements not equal to its CPU model's (mixcard or mixc32) packed bf16 nearest-even, its
 * elements beyond one bf16 ulp of it (counts), and 1 / 0 for the card router's set == the CPU router's on the same
 * input. kind 8 (build 20): the attention side's roles in PN_IK_AF_* `flags` recomputed under the PN_IK_CF_* form
 * in its bits 0-5 (inkling2_ctlattn.h: the controllers and attention norms, the projections, the fp64 attention), then
 * mixc32's FFN mix and the FFN controller (form 0) to the router; its three error slots count the recomputed elements
 * unequal to the trajectory's (the q role's q, r, sink and gate; k; v). */
enum {
    PN_IK_AF_Q = 64u,  /* kind 8: the q role (q, rel, sink, gate) takes the form */
    PN_IK_AF_K = 128u, /* the k role (k, k_dyn) */
    PN_IK_AF_V = 256u, /* the v role (v, v_dyn) */
    PN_IK_AF_QKV = 448u
};
enum {
    PN_IK_RP_MIX = 1u,   /* the FFN mix (+ norm) on the card at hi / lo (its model: mixcard) */
    PN_IK_RP_MIX32 = 2u, /* the FFN mix (+ norm) on the card at three pieces (its model: mixc32) */
    PN_IK_RP_ROUTE = 4u  /* the router on the card (without a mix bit: on ref64's router input) */
};
enum {
    PN_IK_MIX_F64 = 1u,    /* rmsnorms, dots, softmax, the weighted sum and the FFN norm in double */
    PN_IK_MIX_CARD = 2u,   /* the card's ikres arithmetic (ft_tt_ikres_model.h ft_ikr_mix, the norm fused) */
    PN_IK_MIX_REV = 4u,    /* fp32, the rows oldest first (pn_ik_mix: newest block first, oldest, cur) */
    PN_IK_MIX_TREE = 8u,   /* fp32, the dots and the weighted sum's terms as balanced pairwise trees */
    PN_IK_MIX_BLK32 = 16u, /* fp32, the dots summed in 32-element blocks, then the blocks in order */
    PN_IK_MIX_X_SHIFT = 5, /* with CARD: bits 5-8 = the FT_IKR_X_* points carried in fp32 (ft_ikr_mix_x) */
    PN_IK_MIX_BF16 = 512u, /* the mix output packed bf16 nearest-even (the card's pack), then the controller / router */
    PN_IK_MIX_CTL = 1024u, /* a loop visit's controller + FFN norm by pn_ik_control_form (inkling2_ctlform.h) */
    PN_IK_MIX_CF_SHIFT = 11 /* with CTL: bits 11-16 = its PN_IK_CF_* form */
};
#define PN_IK_MIX_X(b) ((unsigned)(b) << PN_IK_MIX_X_SHIFT)
#define PN_IK_MIX_CF(f) (PN_IK_MIX_CTL | ((unsigned)(f) << PN_IK_MIX_CF_SHIFT))

typedef struct {
    const char *name;
    int kind;
    unsigned flags;
    int block;
} pn_ik_probe_variant;

#define PN_IK_CARD (PN_IK_PROBE_POINTS | PN_IK_PROBE_CARRY)
#define PN_IK_FIX (PN_IK_CARD | PN_IK_PROBE_HILO | PN_IK_PROBE_SINKX)
#define PN_IK_FIX3 (PN_IK_CARD | PN_IK_PROBE_H3 | PN_IK_PROBE_SINKX)
#define PN_IK_FIXCARD (PN_IK_FIX | PN_IK_PROBE_LL)
static const pn_ik_probe_variant pn_ik_probe_variants[] = {
    {"ref64", 0, PN_IK_PROBE_F64, 256},
    {"nodense", 2, PN_IK_PROBE_F64, 256},
    {"ord0", 0, 0, 256}, {"ord1", 1, 1, 0}, {"ord2", 0, PN_IK_PROBE_TREE_DOT, 256},
    {"ord3", 0, PN_IK_PROBE_TREE_SUM, 256}, {"ord4", 0, 0, 8}, {"ord5", 0, 0, 16}, {"ord6", 0, 0, 32},
    {"ord7", 1, 7, 0}, {"ord8", 0, PN_IK_PROBE_BIAS_SEQ, 256},
    {"card", 0, PN_IK_CARD, 256},
    {"card-KV", 0, PN_IK_CARD & ~PN_IK_PROBE_KV, 256},
    {"card-IN", 0, PN_IK_CARD & ~PN_IK_PROBE_IN, 256},
    {"card-S", 0, PN_IK_CARD & ~PN_IK_PROBE_S, 256},
    {"card-P", 0, PN_IK_CARD & ~PN_IK_PROBE_P, 256},
    {"only-KV", 0, PN_IK_PROBE_KV, 256},
    {"only-IN", 0, PN_IK_PROBE_IN, 256},
    {"only-S", 0, PN_IK_PROBE_S, 256},
    {"only-P", 0, PN_IK_PROBE_P, 256},
    {"fix", 0, PN_IK_FIX, 256},
    {"fix+KV16", 0, PN_IK_FIX & ~PN_IK_PROBE_HL_KV, 256},
    {"fix+IN16", 0, PN_IK_FIX & ~PN_IK_PROBE_HL_IN, 256},
    {"fix+S16", 0, PN_IK_FIX & ~PN_IK_PROBE_HL_S, 256},
    {"fix+P16", 0, PN_IK_FIX & ~PN_IK_PROBE_HL_P, 256},
    {"fix-KV", 0, PN_IK_FIX & ~PN_IK_PROBE_KV, 256},
    {"fix-IN", 0, PN_IK_FIX & ~PN_IK_PROBE_IN, 256},
    {"fix-S", 0, PN_IK_FIX & ~PN_IK_PROBE_S, 256},
    {"fix-P", 0, PN_IK_FIX & ~PN_IK_PROBE_P, 256},
    {"fix-CY", 0, PN_IK_FIX & ~PN_IK_PROBE_CARRY, 256},
    {"fix3", 0, PN_IK_FIX3, 256},
    {"fixcard", 0, PN_IK_FIXCARD, 256},
    {"fix3-KV", 0, PN_IK_FIX3 & ~PN_IK_PROBE_KV, 256},
    {"fix3-IN", 0, PN_IK_FIX3 & ~PN_IK_PROBE_IN, 256},
    {"fix3-S", 0, PN_IK_FIX3 & ~PN_IK_PROBE_S, 256},
    {"fix3-P", 0, PN_IK_FIX3 & ~PN_IK_PROBE_P, 256},
    {"fix3-CY", 0, PN_IK_FIX3 & ~PN_IK_PROBE_CARRY, 256},
    {"fix3card", 0, PN_IK_FIX3 | PN_IK_PROBE_LL, 256},
    {"c3", 0, PN_IK_PROBE_C3, 256},
    {"c3b24", 0, PN_IK_PROBE_C3 | PN_IK_PROBE_FPU(24), 256},
    {"c3b20", 0, PN_IK_PROBE_C3 | PN_IK_PROBE_FPU(20), 256},
    {"c3b16", 0, PN_IK_PROBE_C3 | PN_IK_PROBE_FPU(16), 256},
    {"c3b12", 0, PN_IK_PROBE_C3 | PN_IK_PROBE_FPU(12), 256},
    {"c3s", 0, PN_IK_PROBE_C3 | PN_IK_PROBE_C3S, 256},
    {"base", 3, 0, 0},
    {"mixself", 4, 0, 0},
    {"mix64", 4, PN_IK_MIX_F64, 0},
    {"mixcard", 4, PN_IK_MIX_CARD, 0},
    {"mixrev", 4, PN_IK_MIX_REV, 0},
    {"mixtree", 4, PN_IK_MIX_TREE, 0},
    {"mixblk32", 4, PN_IK_MIX_BLK32, 0},
    {"attncard", 5, 0, 0},
    {"stream", 5, PN_IK_MIX_CARD, 0},
    /* build 18: the card mix's hi / lo points one at a time in fp32 (FT_IKR_X_*: 1 the rows in G and D, 2 the rows
     * in O, 4 c, 8 O into the norm), all of them, and the three-piece attention with the card mix (C5's form) */
    {"mixc-D", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(1), 0},
    {"mixc-X", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(3), 0},
    {"mixc-C", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(4), 0},
    {"mixc-O", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(8), 0},
    {"mixc32", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15), 0},
    {"attnc3s", 6, 0, 0},
    {"stream3", 6, PN_IK_MIX_CARD, 0},
    {"stream32", 6, PN_IK_MIX_CARD | PN_IK_MIX_X(15), 0},
    /* build 18e: the card replays (kind 7): the router alone, the hi / lo mix, the three-piece mix, and the
     * three-piece mix into the card router (C6's FFN side) */
    {"rrt", 7, PN_IK_RP_ROUTE, 0},
    {"rmix", 7, PN_IK_RP_MIX, 0},
    {"rmix32", 7, PN_IK_RP_MIX32, 0},
    {"rmix32rt", 7, PN_IK_RP_MIX32 | PN_IK_RP_ROUTE, 0},
    /* build 18e: the replays' models with the card's bf16 pack of the mix output (the pack alone) */
    {"mixcardb", 4, PN_IK_MIX_CARD | PN_IK_MIX_BF16, 0},
    {"mixc32b", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_BF16, 0},
    /* build 19: mixc32's output into the FFN controller under a card form (PN_IK_CF_*: 1 x bf16, 2 x hi / lo, 4 / 8
     * the message, 16 the norms read the hi pieces, 32 the card's gates packed bf16). ctlself (form 0) and ctlxb must
     * equal mixc32 and mixc32b; ctlcard is the card today; ctlf2 / ctlf3 the fused gates at two / three pieces with
     * the norms on the hi strips, ctlh2 at two pieces with the norms on the pieces too. */
    {"ctlself", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(0), 0},
    {"ctlxb", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(1), 0},
    {"ctlcard", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(1 | 4 | 16 | 32), 0},
    {"ctlgate", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(32), 0},
    {"ctlmsg", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(4), 0},
    {"ctlx2", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(2), 0},
    {"ctlf3", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(16), 0},
    {"ctlf2", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(2 | 8 | 16), 0},
    {"ctlh2", 4, PN_IK_MIX_CARD | PN_IK_MIX_X(15) | PN_IK_MIX_CF(2 | 8), 0},
    /* build 20 (6e): the attention side's q / k / v inputs under a card form (PN_IK_CF_* as build 19's; off the loop
     * visits only the x bits act: the mix output's format into the attention norm), the fp64 attention, mixc32's FFN.
     * aself (form 0) must equal mixc32; acard is the card today on every role, acard-q / -k / -v on one role alone. */
    {"aself", 8, PN_IK_AF_QKV, 0},
    {"acard", 8, PN_IK_AF_QKV | 1 | 4 | 16 | 32, 0},
    {"acard-q", 8, PN_IK_AF_Q | 1 | 4 | 16 | 32, 0},
    {"acard-k", 8, PN_IK_AF_K | 1 | 4 | 16 | 32, 0},
    {"acard-v", 8, PN_IK_AF_V | 1 | 4 | 16 | 32, 0},
    {"axb", 8, PN_IK_AF_QKV | 1, 0},
    {"amsg", 8, PN_IK_AF_QKV | 4, 0},
    {"af3", 8, PN_IK_AF_QKV | 16, 0},
    {"agate", 8, PN_IK_AF_QKV | 32, 0},
    {"ax2", 8, PN_IK_AF_QKV | 2, 0},
    {"ah2", 8, PN_IK_AF_QKV | 2 | 8, 0},
};
#define PN_IK_PROBE_NV ((int)(sizeof pn_ik_probe_variants / sizeof pn_ik_probe_variants[0]))

typedef struct {
    const float *q;     /* [hd] after clip / tau, unscaled */
    const float *r;     /* [n_rel] after clip / tau */
    const float *k, *v; /* row j at k + j * kd: this head's group */
    const float *bias;  /* [rel_rows][n_rel], or NULL */
    int n, hd, kd, n_rel, rel_rows, swa;
    float sink, scale;
} pn_ik_probe;

/* One head. out [hd]. s [n] (the unshifted scores; masked rows 0) and w [n + 1] (the normalised weights,
 * the sink's last) may be NULL. block: positions a flash step (256 the card's at these lengths). */
void pn_ik_probe_attend(const pn_ik_probe *pb, unsigned flags, int block, float *out, double *s, double *w);

#endif
