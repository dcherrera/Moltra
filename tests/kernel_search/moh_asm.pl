#!/usr/bin/perl
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# moh_asm.pl — rewrite a magic-OR-hoist kernel source so the per-element AND goes through
# inline PTX. Written in C, (w | E) & (m | E) is folded back to (w & m) | E by the compiler and
# the moh candidates come out PTX-identical to their base; the asm AND is opaque to that fold.
# Same bits either way (tests/kernel_search/test_magic_or.c). Filters stdin to stdout; dies if
# nothing matched.
use strict;
undef $/;
my $src = <STDIN>;
my $def = <<'EOF';
/* Kernel search: an AND the compiler cannot re-associate, so the hoisted exponent OR stays
 * hoisted (in C the compiler folds (w | E) & (m | E) back to (w & m) | E). */
__device__ __forceinline__ unsigned int fc_ks_and(unsigned int a, unsigned int b) {
    unsigned int r;
    asm("and.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
EOF
$src =~ s{\n((?:/\*(?:(?!\*/).)*?\*/\n))(#define FC_MAGIC_NIB_E\(|__device__ __forceinline__ float fc_kq_magic_e\()}{\n$def$1$2}s
    or die "moh_asm: no moh definition anchor\n";
my $n = ($src =~ s/__int_as_float\(\(we\) & \(/__int_as_float(fc_ks_and((we), /g);
$n += ($src =~ s/__uint_as_float\(we & \(0x4B000000u \| mask\)\)/__uint_as_float(fc_ks_and(we, 0x4B000000u | mask))/g);
die "moh_asm: no moh AND found\n" unless $n;
print STDERR "moh_asm: $n ANDs rewritten\n";
print $src;
