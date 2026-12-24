#!/bin/bash
# Red-proof for tests/test_rife_ops_blas: each mutant breaks the BLAS backend (src/models/rife_ops_blas.c); the test
# must fail on every one (the control mutant changes nothing and must pass). Run from the repo root.
set -u
D=build/scratch/rife_ops_blas_mutants
mkdir -p "$D"
if [ "$(uname -s)" = Darwin ]; then BL="-DACCELERATE_NEW_LAPACK -framework Accelerate"; else BL="-lopenblas"; fi
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife_ops_blas.c > "$D/rife_ops_blas.c"
    if [ "$3" = fail ] && cmp -s src/models/rife_ops_blas.c "$D/rife_ops_blas.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/models/rife.h src/models/rife_ops_cpu_internal.h "$D/"
    # shellcheck disable=SC2086
    cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -DUSE_BLAS -I. -o "$D/t" tests/test_rife_ops_blas.c \
        "$D/rife_ops_blas.c" src/models/rife_ops_cpu.c src/models/rife.c src/models/rife_arch.c -lm $BL \
        || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control    's/x/x/' pass
mut conv_trans 's/CblasNoTrans, CblasNoTrans, p->c_out, np, k,/CblasTrans, CblasNoTrans, p->c_out, np, k,/' fail
mut conv_epi   's/pn_rife_cpu_bias_act(y, bias, p->c_out, (size_t)np, p->leaky);//' fail
mut stride     's/pn_rife_cpu_im2col3x3(col, x, p->c_in, p->h, p->w, p->stride, oh, ow);/pn_rife_cpu_im2col3x3(col, x, p->c_in, p->h, p->w, 1, oh, ow);/' fail
mut convt_tr   's/CblasRowMajor, CblasTrans, CblasNoTrans, m, np, p->c_in/CblasRowMajor, CblasNoTrans, CblasNoTrans, m, np, p->c_in/' fail
mut convt_bias 's/pn_rife_cpu_col2im4x4s2(y, cols, bias,/pn_rife_cpu_col2im4x4s2(y, cols, NULL,/' fail
mut unused     's/    g_blas.conv3x3 = blas_conv3x3;//' fail
mut check      's/if (pn_rife_cpu_conv_check(p, y, x, wt))/if (!p)/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
