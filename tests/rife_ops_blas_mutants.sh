#!/bin/bash
# Red-proof for tests/test_rife_ops_blas: each mutant breaks the host backend (src/models/rife_ops_blas.c); the test
# must fail on every one (the control mutant changes nothing and must pass). Run from the repo root.
set -u
F=${FOUNDRY:-$( [ -f foundry/cuda_kernels/rife_math.h ] && echo foundry || echo ../foundry )}
D=build/scratch/rife_ops_blas_mutants
mkdir -p "$D"
if [ "$(uname -s)" = Darwin ]; then BL="-DACCELERATE_NEW_LAPACK -framework Accelerate"; else BL="-lopenblas"; fi
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife_ops_blas.c > "$D/rife_ops_blas.c"
    if [ "$3" = fail ] && cmp -s src/models/rife_ops_blas.c "$D/rife_ops_blas.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/models/rife.h src/models/rife_ops_cpu_internal.h src/models/rife_ops_neon.h "$D/"
    # shellcheck disable=SC2086
    cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -DUSE_BLAS -pthread -I"$F" -I. -o "$D/t" tests/test_rife_ops_blas.c \
        "$D/rife_ops_blas.c" src/models/rife_ops_neon.c src/models/rife_ops_cpu.c src/models/rife.c src/models/rife_arch.c \
        -lm $BL \
        || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control    's/x/x/' pass
mut conv_trans 's/CblasNoTrans, CblasNoTrans, p->c_out, np, k,/CblasTrans, CblasNoTrans, p->c_out, np, k,/' fail
mut conv_epi   's/    par_rows(p->c_out, bias_rows, &e);//' fail
mut stride     's/\.stride = p->stride,/.stride = 1,/' fail
mut convt_tr   's/CblasRowMajor, CblasTrans, CblasNoTrans, m, np, p->c_in/CblasRowMajor, CblasNoTrans, CblasNoTrans, m, np, p->c_in/' fail
mut convt_bias 's/\.cols = cols, \.bias = bias,/.cols = cols, .bias = NULL,/' fail
mut unused     's/    g_blas.conv3x3 = blas_conv3x3;//' fail
mut warp_reg   's/    g_blas.warp = blas_warp;//' fail
mut split      's/(int)((long long)n \* (i + 1) \/ t)}/(int)((long long)n * (i + 1) \/ t) - 1}/' fail
mut resize_mul 's/\.w_out = w_out, \.mul = mul,/.w_out = w_out, .mul = 1.0f,/' fail
mut check      's/if (pn_rife_cpu_conv_check(p, y, x, wt))/if (!p)/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
