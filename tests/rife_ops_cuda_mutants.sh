#!/bin/bash
# Red-proof for tests/test_rife_ops_cuda (ONE K80 die, USE_CUDA=1): each mutant breaks the CUDA op table
# (src/models/rife_ops_cuda.c); the test (quick) must fail on every one (the control mutant changes nothing
# and must pass). Run from the repo root on a CUDA host: FOUNDRY=<foundry> bash tests/rife_ops_cuda_mutants.sh
set -u
F=${FOUNDRY:-$( [ -f foundry/cuda_kernels/rife_math.h ] && echo foundry || echo ../foundry )}
D=build/scratch/rife_ops_cuda_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/models/rife_ops_cuda.c > "$D/rife_ops_cuda.c"
    if [ "$3" = fail ] && cmp -s src/models/rife_ops_cuda.c "$D/rife_ops_cuda.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f tests/test_rife_ops_cuda
    cp src/models/rife_ops_cuda.h src/models/rife.h "$D/"
    make -s USE_CUDA=1 FOUNDRY="$F" RIFE_CUDA_SRC="$D/rife_ops_cuda.c" tests/test_rife_ops_cuda > "$D/make.txt" 2>&1 \
        || { echo "$1: does not build"; tail -5 "$D/make.txt"; fail=1; return; }
    if ./tests/test_rife_ops_cuda quick > "$D/run.txt" 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control    's/x/x/' pass
mut stride     's/p->stride, 1, 1, 1, 1, 0, 0}/1, 1, 1, 1, 1, 0, 0}/' fail
mut gemm_order 's/fc_sgemm_nt_ctx(c->fc, bw, col, by, p->c_out, np, k)/fc_sgemm_nt_ctx(c->fc, col, bw, by, np, p->c_out, k)/' fail
mut leaky      's/fc_bias_leaky_chw_ctx(c->fc, by, bb, p->c_out, np, p->leaky)/fc_bias_leaky_chw_ctx(c->fc, by, bb, p->c_out, np, 0)/' fail
mut transpose  's/t\[(size_t)r \* c_in + ci\] = h\[(size_t)ci \* m + r\];/t[(size_t)r * c_in + ci] = h[(size_t)r * c_in + ci];/' fail
mut convt_bias 's/fc_col2im_4x4s2_ctx(c->fc, cols, bb, by,/fc_col2im_4x4s2_ctx(c->fc, cols, NULL, by,/' fail
mut wt_key     's/if (c->wt\[i\].w == wt)/if (1)/' fail
mut view_off   's/(uint64_t)(uintptr_t)p - c->a\[i\].addr);/0);/' fail
mut pad_clear  's/fc_fill_f32_ctx(c->fc, by, 0.0f, ch \* hp \* wp) || planes/planes/' fail
mut crop_pitch 's/planes(c, by, bx, ch, h, w, h, w, hp, wp)/planes(c, by, bx, ch, h, w, h, w, hp, w)/' fail
mut axpy_k     's/ || k != 1.0f//' fail
mut rgb8_in    's/fc_buffer_from_cpu_n(b, rgb, 3 \* hw);/fc_buffer_from_cpu_n(b, rgb, 3 * hw - 3);/' fail
mut rgb8_out   's/fc_buffer_to_cpu_at(b, rgb, 0, 3 \* hw);/fc_buffer_to_cpu_at(b, rgb, 0, 3 * hw - 3);/' fail
rm -f tests/test_rife_ops_cuda
make -s USE_CUDA=1 FOUNDRY="$F" tests/test_rife_ops_cuda > /dev/null 2>&1 || { echo "clean rebuild failed"; fail=1; }
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
