#!/bin/bash
# Red-proof for tests/test_rife_ops: each mutant breaks one op in src/models/rife_ops_cpu.c; the test
# must fail on every one (the control mutant changes nothing and must pass). Run from the repo root.
set -u
F=${FOUNDRY:-$( [ -f foundry/cuda_kernels/rife_math.h ] && echo foundry || echo ../foundry )}
D=build/scratch/rife_ops_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife_ops_cpu.c > "$D/rife_ops_cpu.c"
    if [ "$3" = fail ] && cmp -s src/models/rife_ops_cpu.c "$D/rife_ops_cpu.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/models/rife.h src/models/rife_ops_cpu_internal.h "$D/"
    cc -std=c11 -O1 -fno-fast-math -ffp-contract=off -I"$F" -I. -o "$D/t" tests/test_rife_ops.c "$D/rife_ops_cpu.c" -lm \
        || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control   's/x/x/' pass
mut leaky     's/v \* PN_RIFE_LEAKY_SLOPE : v;/v : v;/' fail
mut im2col    's/int iy = oy \* stride - 1 + ky;/int iy = oy * stride + ky;/' fail
mut stride2   's/int ix = ox \* stride - 1 + kx;/int ix = ox - 1 + kx;/' fail
mut bias      's/float b = bias ? bias\[co\] : 0.0f;/float b = 0.0f;/' fail
mut convt_tap 's/int iy = (oy + 1 - ky) \/ 2;/int iy = (oy - ky) \/ 2;/' fail
mut convt_wt  's/wt\[(size_t)ci \* m + r\]/wt[(size_t)r * p->c_in + ci]/' fail
mut resconv   's/float pr = conv\[at\] \* beta\[ch\];/float pr = conv[at];/' fail
mut shuffle   's/(4 \* k + 2 \* a + b)/(4 * k + a + 2 * b)/' fail
mut corners   's/((float)o + 0.5f) \* scale - 0.5f/(float)o * scale/' fail
mut edge      's/\*i1 = i < n_in - 1 ? i + 1 : i;/*i1 = i + 1;/' fail
mut mul       's/dst\[ox\] = v \* mul;/dst[ox] = v;/' fail
mut im2col_lo 's/int lo = kx == 0 ? 1 : 0,/int lo = 0,/' fail
mut im2col_hi 's/(w - kx) \/ stride + 1;/(w - kx) \/ stride + 2;/' fail
mut border    's/sx = sx < 0.0f ? 0.0f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);//' fail
mut warp_y    's/float sx = (float)j + fx\[at\], sy = (float)i + fy\[at\];/float sx = (float)j + fx[at], sy = (float)i + fx[at];/' fail
mut blend     's/float pa = a\[at\] \* s, pb = b\[at\] \* r;/float pa = a[at] * r, pb = b[at] * s;/' fail
mut axpy      's/float pr = y\[i\] \* k;/float pr = y[i];/' fail
mut pad       's/memset(y, 0, (size_t)c \* hp \* wp \* sizeof(float));//' fail
mut crop      's/x + ((size_t)ch \* hp + i) \* wp/x + ((size_t)ch * h + i) * w/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
