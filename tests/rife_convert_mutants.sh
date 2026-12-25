#!/bin/bash
# Red-proof for tests/test_rife_convert: each mutant removes one check from src/convert/rife_convert.c;
# the test must fail on every one (the control mutant changes nothing and must pass).
# Run from the repo root: bash tests/rife_convert_mutants.sh [FOUNDRY=path]
set -u
F=${FOUNDRY:-$( [ -f foundry/pth/pth.c ] && echo foundry || echo ../foundry )}
SRC="src/models/rife_arch.c src/formats/gguf_stream_write.c src/formats/gguf_kv_write.c src/formats/gguf.c
     src/formats/gguf_dequant.c src/formats/gguf_tiled.c $F/tt/convert/ft_bfp.c src/core/mem/pn_host_admission.c
     src/core/mem/pn_host_signals.c src/core/pn_log.c $F/pth/pth.c $F/safetensors/safetensors.c $F/tt/convert/ft_sha256.c
     $F/tt/convert/ft_gguf_write.c"
D=build/scratch/rife_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/convert/rife_convert.c > "$D/rife_convert.c"
    if [ "$3" = fail ] && cmp -s src/convert/rife_convert.c "$D/rife_convert.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cp src/convert/rife_convert.h "$D/"
    cc -std=c11 -O1 -I"$F" -I. -Isrc/convert -pthread -DMOLTRA_IN_TREE -o "$D/t" tests/test_rife_convert.c \
        "$D/rife_convert.c" $SRC -lm || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control 's/x/x/' pass
mut dims    's/(uint64_t)spec\[i\].shape\[spec\[i\].ndim - 1 - d\]/(uint64_t)spec[i].shape[d]/' fail
mut prefix  's/return strncmp(name, "module.", 7) == 0 ? name + 7 : name;/return name;/' fail
mut shape   's/ok = t->shape\[d\] == spec\[i\].shape\[d\];/ok = 1;/' fail
mut f32     's/if (t->dtype != FS_DTYPE_F32)/if (0)/' fail
mut strict  's/pt_open_ex(pkl, PT_OPEN_STRICT,/pt_open_ex(pkl, 0,/' fail
mut train_off  's/return strncmp(name, "teacher.", 8) == 0 || strncmp(name, "caltime.", 8) == 0;/return 0;/' fail
mut train_any  's/return strncmp(name, "teacher.", 8) == 0 ||/return 1 ||/' fail
mut train_skip 's/^        if (training_only(name))$/        if (0)/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
