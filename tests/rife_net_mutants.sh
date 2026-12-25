#!/bin/bash
# Red-proof for tests/test_rife_net: each mutant breaks one piece of the forward in src/models/rife.c; the
# test must fail on every one (the control mutant changes nothing and must pass). Run from the repo root.
set -u
F=${FOUNDRY:-$( [ -f foundry/cuda_kernels/rife_math.h ] && echo foundry || echo ../foundry )}
D=build/scratch/rife_net_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife.c > "$D/rife.c"
    if [ "$3" = fail ] && cmp -s src/models/rife.c "$D/rife.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/models/rife.h src/models/rife_arch.h "$D/"
    cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -I"$F" -I. -o "$D/t" tests/test_rife_net.c "$D/rife.c" \
        src/models/rife_ops_cpu.c src/models/rife_arch.c -lm || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control  's/x/x/' pass
mut residual 's/o->axpy(be, n->flow, n->up, 1.0f, 4 \* P)/o->copy(be, n->flow, n->up, 4 * P)/' fail
mut up_mul   's/hs, ws, hp, wp, s)/hs, ws, hp, wp, 1.0f)/' fail
mut warp_img1 's/n->img\[1\], n->flow + 2 \* P, 3/n->img[1], n->flow, 3/' fail
mut pad      's/(int)(pad_to \/ scale)/pad_to/' fail
mut blend    's/o->blend(be, bl, cat, cat + 3 \* P,/o->blend(be, bl, cat + 3 * P, cat,/' fail
mut mask_ch  's/n->up + 4 \* P, 3, (int)P)/n->up + 5 * P, 3, (int)P)/' fail
mut shift    's/n->img\[0\] = n->img\[1\], n->feat\[0\] = n->feat\[1\];/n->img[0] = n->img[1];/' fail
mut t_fill   's/o->fill(be, cat + 14 \* P, t, P)/o->fill(be, cat + 14 * P, 0.5f, P)/' fail
mut scales   's/n->s\[i\] = (float)pn_rife_scale_list\[i\] \/ scale;/n->s[i] = (float)pn_rife_scale_list[i];/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
