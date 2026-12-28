#!/bin/bash
# Red-proof for the NEON rows in tests/test_rife_ops_blas: each mutant breaks src/models/rife_ops_neon.c; the test
# must fail on every one (the control mutant changes nothing and must pass). A mutant that passes would also show
# the backend is not running the NEON rows. FMA mutants prove bit-exactness depends on unfused products.
# NEON targets only. Run from the repo root.
set -u
F=${FOUNDRY:-$( [ -f foundry/cuda_kernels/rife_math.h ] && echo foundry || echo ../foundry )}
D=build/scratch/rife_ops_neon_mutants
mkdir -p "$D"
if [ "$(uname -s)" = Darwin ]; then BL="-DACCELERATE_NEW_LAPACK -framework Accelerate"; else BL="-lopenblas"; fi
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife_ops_neon.c > "$D/rife_ops_neon.c"
    if [ "$3" = fail ] && cmp -s src/models/rife_ops_neon.c "$D/rife_ops_neon.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/models/rife.h src/models/rife_ops_cpu_internal.h src/models/rife_ops_neon.h "$D/"
    # shellcheck disable=SC2086
    cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -DUSE_BLAS -pthread -I"$F" -I. -o "$D/t" tests/test_rife_ops_blas.c \
        src/models/rife_ops_blas.c "$D/rife_ops_neon.c" src/models/rife_ops_cpu.c src/models/rife.c \
        src/models/rife_arch.c -lm $BL || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control     's/x/x/' pass
mut gather_lane 's/v = vsetq_lane_f32(s\[vgetq_lane_s32(at, 2)\], v, 2);/v = vsetq_lane_f32(s[vgetq_lane_s32(at, 1)], v, 2);/' fail
mut contiguous  's/vmulq_f32(wl.val\[0\], vld1q_f32(row + ox))/vmulq_f32(wl.val[0], vld1q_f32(row + ox + 1))/' fail
mut across_gath 's/vmulq_f32(wl.val\[1\], gather4(row, ix.val\[1\]))/vmulq_f32(wl.val[1], gather4(row, ix.val[0]))/' fail
mut across_tail 's/t\[ox\] = w0 \* row\[x0\] + w1 \* row\[x1\];/t[ox] = w0 * row[x0] + w1 * row[x0];/' fail
mut cache_key   's/k1 = (long)ch \* h_in + y1;/k1 = (long)ch * h_in + y0;/' fail
mut cache_chan  's/long k0 = (long)ch \* h_in + y0, k1 = (long)ch \* h_in + y1;/long k0 = y0, k1 = y1;/' fail
mut vertical    's/vmulq_f32(vh1, vld1q_f32(bot + ox))/vmulq_f32(vh1, vld1q_f32(top + ox))/' fail
mut vert_tail   's/float v = h0 \* top\[ox\] + h1 \* bot\[ox\];/float v = h0 * top[ox] + h1 * top[ox];/' fail
mut resize_fma  's/vst1q_f32(t + ox, vaddq_f32(vmulq_f32(wl.val\[0\], gather4(row, ix.val\[0\])),/vst1q_f32(t + ox, vfmaq_f32(vmulq_f32(wl.val[1], gather4(row, ix.val[1])), wl.val[0], gather4(row, ix.val[0])));if(0)(void)(vaddq_f32(vmulq_f32(wl.val[0], gather4(row, ix.val[0])),/' fail
mut warp_lane   's/const int32x4_t lane = {0, 1, 2, 3};/const int32x4_t lane = {0, 0, 2, 3};/' fail
mut warp_clamp  's/sx = clamp0(sx, wm1);/sx = clamp0(sx, hm1);/' fail
mut warp_edge   's/int32x4_t x1 = vminq_s32(vaddq_s32(x0, k1), iw1)/int32x4_t x1 = vminq_s32(x0, iw1)/' fail
mut warp_wt     's/ne = vmulq_f32(ax, by)/ne = vmulq_f32(bx, by)/' fail
mut warp_fma    's/v = vaddq_f32(v, vmulq_f32(ne, gather4(s, a01)));/v = vfmaq_f32(v, ne, gather4(s, a01));/' fail
mut warp_tail   's/float sx = (float)j + fx\[at\], sy = (float)i + fy\[at\];/float sx = (float)j + fx[at], sy = (float)i + fx[at];/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
