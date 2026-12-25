#!/bin/bash
# Red-proof for tests/test_rife_convert: each mutant removes one check from src/convert/rife_convert.c or
# src/models/rife_load.c; the test must fail on every one (the control mutant changes nothing and must pass).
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
mut() {  # name file sed-expression expect(pass|fail): the file is src/convert/rife_convert.c or src/models/rife_load.c
    cp src/convert/rife_convert.c src/convert/rife_convert.h src/models/rife_load.c src/models/rife_load.h "$D/"
    sed "$3" "$2" > "$D/$(basename "$2")"
    if [ "$4" = fail ] && cmp -s "$2" "$D/$(basename "$2")"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/t"
    cc -std=c11 -O1 -I"$F" -I. -Isrc/convert -Isrc/models -pthread -DMOLTRA_IN_TREE -o "$D/t" tests/test_rife_convert.c \
        "$D/rife_convert.c" "$D/rife_load.c" $SRC -lm || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$4" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $4"; fail=1; fi
}
C=src/convert/rife_convert.c L=src/models/rife_load.c
mut control     $C 's/x/x/' pass
mut dims        $C 's/(uint64_t)spec\[i\].shape\[spec\[i\].ndim - 1 - d\]/(uint64_t)spec[i].shape[d]/' fail
mut prefix      $C 's/return strncmp(name, "module.", 7) == 0 ? name + 7 : name;/return name;/' fail
mut shape       $C 's/ok = t->shape\[d\] == spec\[i\].shape\[d\];/ok = 1;/' fail
mut f32         $C 's/if (t->dtype != FS_DTYPE_F32)/if (0)/' fail
mut strict      $C 's/pt_open_ex(pkl, PT_OPEN_STRICT,/pt_open_ex(pkl, 0,/' fail
mut bind_name   $L 's/memcmp(ti->name.data, s->name, ti->name.len) != 0)/0)/' fail
mut bind_type   $L 's/if (ti->type != GGUF_QUANT_F32)/if (0)/' fail
mut bind_shape  $L 's/ok = ti->dims\[d\] == (uint64_t)s->shape\[s->ndim - 1 - d\];/ok = 1;/' fail
mut bind_bounds $L 's/if (end > f->data_size || /if (/' fail
mut bind_count  $L 's/if (f->n_tensors != PN_RIFE_TENSORS)/if (f->n_tensors < PN_RIFE_TENSORS - 1)/' fail
mut bind_ptr    $L 's/(const char \*)f->data + ti->offset)/(const char *)f->data)/' fail
mut train_off   $C 's/return strncmp(name, "teacher.", 8) == 0 || strncmp(name, "caltime.", 8) == 0;/return 0;/' fail
mut train_any   $C 's/return strncmp(name, "teacher.", 8) == 0 ||/return 1 ||/' fail
mut train_skip  $C 's/^        if (training_only(name))$/        if (0)/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
