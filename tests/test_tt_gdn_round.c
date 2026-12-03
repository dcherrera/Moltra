/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_gdn_round.c — `PN_TT_GDN_ROUND` (pn_tt_gdn_round.h), NO CARD.
 *
 * The knob parses to a level (dswap1 by default, 0 = off, 1 = d1, 2 = dswap1, anything else off);
 * d1 gives gdn and gdnc DELTA descriptors foundry's state round bit, dswap1 adds the gdn
 * decay-swap bit, CONV gets none; the bits encode into word 14 alone and survive the DELTA head
 * split every member slice is cut from. Build with -DPN_TT_GDN_ROUND_RED to see it fail (CONV
 * gets the bits).
 */
#include "../src/accel/tt/pn_tt_gdn_conv_split.h"
#include "../src/accel/tt/pn_tt_gdn_round.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "tt/ft_tt_op_gdn.h"
#include "tt/ft_tt_op_gdnc.h"

static int g_failed, g_run;

static void check(int ok, const char *what)
{
    g_run++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", what);
    }
}

/* ft_tt_op_gdn.c's CB placement is never called here; this keeps the link to the encoder. */
int ft_tt_op_cb_place(const ft_tt_op_cb_request *requests, unsigned count,
                      ft_tt_launch_cb_entry *out_entries, void *buffer, size_t buffer_bytes,
                      uint64_t *out_mask)
{
    (void)requests, (void)count, (void)out_entries, (void)buffer, (void)buffer_bytes;
    (void)out_mask;
    return FT_TT_EINVAL;
}

static ft_tt_op_operand operand(uint32_t address)
{
    ft_tt_op_operand out;

    memset(&out, 0, sizeof(out));
    out.x = 1u;
    out.y = 2u;
    out.address = address;
    out.tile_bytes = FT_TT_OP_TILE_BYTES_FP32;
    return out;
}

/** A Qwen3.8 DELTA (48 v-heads, S 128). */
static ft_tt_op_gdn_request delta_request(void)
{
    ft_tt_op_gdn_request request;

    memset(&request, 0, sizeof(request));
    request.phase = FT_TT_OP_GDN_PHASE_DELTA;
    request.state_size = 128u;
    request.v_heads = 48u;
    request.k_heads = 16u;
    request.conv_dim = 10240u;
    request.conv_taps = 4u;
    request.activation_in = operand(0x00100000u);
    request.activation_out = operand(0x00200000u);
    request.gate = operand(0x00300000u);
    request.state_recurrent = operand(0x00400000u);
    return request;
}

static void test_parse(void)
{
    check(pn_tt_gdn_round_parse(NULL) == PN_TT_GDN_ROUND_DSWAP1, "unset is the default, dswap1");
    check(pn_tt_gdn_round_parse("") == PN_TT_GDN_ROUND_DSWAP1, "empty is the default, dswap1");
    check(pn_tt_gdn_round_parse("0") == PN_TT_GDN_ROUND_OFF, "0 is off");
    check(pn_tt_gdn_round_parse("1") == PN_TT_GDN_ROUND_D1, "1 is d1");
    check(pn_tt_gdn_round_parse("2") == PN_TT_GDN_ROUND_DSWAP1, "2 is dswap1");
    check(pn_tt_gdn_round_parse("3") == PN_TT_GDN_ROUND_OFF, "an unknown level is off");
}

static void test_flags(void)
{
    check(pn_tt_gdn_round_gdn_flags(FT_TT_OP_GDN_PHASE_DELTA, PN_TT_GDN_ROUND_D1) ==
              FT_TT_OP_GDN_FLAG_STATE_ROUND, "gdn DELTA d1 gets the round bit only");
    check(pn_tt_gdn_round_gdn_flags(FT_TT_OP_GDN_PHASE_DELTA, PN_TT_GDN_ROUND_DSWAP1) ==
              (FT_TT_OP_GDN_FLAG_STATE_ROUND | FT_TT_OP_GDN_FLAG_DECAY_SWAP),
          "gdn DELTA dswap1 gets round and swap");
    check(pn_tt_gdn_round_gdn_flags(FT_TT_OP_GDN_PHASE_DELTA, PN_TT_GDN_ROUND_OFF) == 0u,
          "gdn DELTA off gets nothing");
    check(pn_tt_gdn_round_gdn_flags(FT_TT_OP_GDN_PHASE_CONV, PN_TT_GDN_ROUND_DSWAP1) == 0u,
          "gdn CONV gets nothing");
    check(pn_tt_gdn_round_gdnc_flags(FT_TT_OP_GDNC_PHASE_DELTA, PN_TT_GDN_ROUND_DSWAP1) ==
              FT_TT_OP_GDNC_DELTA_FLAG_STATE_ROUND, "gdnc DELTA dswap1 gets the round bit only");
    check(pn_tt_gdn_round_gdnc_flags(FT_TT_OP_GDNC_PHASE_DELTA, PN_TT_GDN_ROUND_OFF) == 0u,
          "gdnc DELTA off gets nothing");
    check(pn_tt_gdn_round_gdnc_flags(FT_TT_OP_GDNC_PHASE_CONV, PN_TT_GDN_ROUND_D1) == 0u,
          "gdnc CONV gets nothing");
}

static void test_encode_and_split(void)
{
    ft_tt_op_gdn_request request = delta_request(), conv, slice;
    uint32_t base[FT_TT_OP_GDN_WORDS], words[FT_TT_OP_GDN_WORDS];
    uint32_t w, moved = 0u, member, kept = 0u;

    check(ft_tt_op_gdn_parameters(&request, base) == FT_TT_OK, "the DELTA control encodes");
    request.flags |= pn_tt_gdn_round_gdn_flags(request.phase, PN_TT_GDN_ROUND_DSWAP1);
    check(ft_tt_op_gdn_parameters(&request, words) == FT_TT_OK, "the rounded DELTA encodes");
    check(words[FT_TT_OP_GDN_FLAGS] == (base[FT_TT_OP_GDN_FLAGS] | FT_TT_OP_GDN_FLAG_STATE_ROUND |
                                        FT_TT_OP_GDN_FLAG_DECAY_SWAP),
          "word 14 gains the two bits");
    for (w = 0; w < FT_TT_OP_GDN_WORDS; w++)
        moved += w != FT_TT_OP_GDN_FLAGS && words[w] != base[w];
    check(moved == 0u, "no other word moves");
    for (member = 0; member < 4u; member++) {
        if (pn_tt_gdn_slice(&request, 4u, member, 2u, PN_TT_GDN_SLICE_EXACT, &slice) == 0 &&
            ft_tt_op_gdn_parameters(&slice, words) == FT_TT_OK &&
            (words[FT_TT_OP_GDN_FLAGS] & FT_TT_OP_GDN_FLAG_DECAY_SWAP) != 0u)
            kept++;
    }
    check(kept == 4u, "every member of a 4-way head split keeps the swap bit");

    conv = delta_request();
    conv.phase = FT_TT_OP_GDN_PHASE_CONV;
    conv.conv_weight = conv.gate;
    conv.state_conv = conv.state_recurrent;
    memset(&conv.gate, 0, sizeof(conv.gate));
    memset(&conv.state_recurrent, 0, sizeof(conv.state_recurrent));
    conv.flags |= pn_tt_gdn_round_gdn_flags(conv.phase, PN_TT_GDN_ROUND_DSWAP1);
    check(ft_tt_op_gdn_parameters(&conv, words) == FT_TT_OK, "a CONV with the knob on encodes");
}

int main(void)
{
    test_parse();
    test_flags();
    test_encode_and_split();
    printf("test_tt_gdn_round: %d/%d passed\n", g_run - g_failed, g_run);
    return g_failed == 0 ? 0 : 1;
}
