#!/bin/bash
# Red-proof for tests/test_voicechat_convert: each mutant breaks one rule of src/convert/voicechat_convert*.c; the
# test must fail on every one (the control mutant changes nothing and must pass).
# Run from the repo root: bash tests/voicechat_convert_mutants.sh [FOUNDRY=path]
set -u
F=${FOUNDRY:-$( [ -f foundry/safetensors/safetensors.c ] && echo foundry || echo ../foundry )}
SRC="src/formats/gguf_stream_write.c src/formats/gguf_kv_write.c src/formats/gguf.c src/formats/gguf_dequant.c
     src/formats/gguf_tiled.c $F/tt/convert/ft_bfp.c src/core/mem/pn_host_admission.c src/core/mem/pn_host_signals.c
     src/core/pn_log.c src/serve/json_reader.c src/serve/json_writer.c $F/safetensors/safetensors.c
     $F/tt/convert/ft_sha256.c $F/tt/convert/ft_gguf_write.c"
D=build/scratch/voicechat_mutants
mkdir -p "$D"
fail=0
mut() {  # name file sed-expression expect(pass|fail); file is one of src/convert/voicechat_convert*.c
    rm -f "$D"/*
    cp src/convert/voicechat_convert*.c src/convert/voicechat_convert*.h "$D/"
    sed "$3" "$2" > "$D/$(basename "$2")"
    if [ "$4" = fail ] && cmp -s "$2" "$D/$(basename "$2")"; then echo "$1: not applied"; fail=1; return; fi
    cc -std=c11 -O1 -I"$F" -I. -Isrc/convert -pthread -DMOLTRA_IN_TREE -o "$D/t" tests/test_voicechat_convert.c \
        "$D"/voicechat_convert*.c $SRC -lm || { echo "$1: does not build"; fail=1; return; }
    if "$D/t" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$4" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $4"; fail=1; fi
}
C=src/convert/voicechat_convert.c M=src/convert/voicechat_convert_meta.c N=src/convert/voicechat_convert_names.c
T=src/convert/voicechat_convert_tok.c H=src/convert/voicechat_convert_hf.c
mut control      $C 's/x/x/' pass
mut split_zxbc   $M 's/{(int32_t)(heads \* hd), (int32_t)(heads \* hd + 2 \* groups \* state),/{(int32_t)(heads * hd + 2 * groups * state), (int32_t)(heads * hd),/' fail
mut split_check  $M 's/int ok = t && t->ndim == 2 && t->shape\[0\] == (int64_t)split\[0\] + split\[1\] + split\[2\];/int ok = 1;/' fail
mut bf16_trunc   $C 's/return (uint16_t)((bits + 0x7fffu + ((bits >> 16) \& 1u)) >> 16);/return (uint16_t)(bits >> 16);/' fail
mut bf16_ties    $C 's/ + ((bits >> 16) \& 1u)//' fail
mut dims         $C 's/(uint64_t)info->shape\[info->ndim - 1 - d\]/(uint64_t)info->shape[d]/' fail
mut scalar       $C 's/info->ndim ? (uint32_t)info->ndim : 1;/(uint32_t)info->ndim;/' fail
mut unknown_ok   $C 's/^        if (!ok) {$/        if (0) {/' fail
mut f32_as_bf16  $C 's/if (tab\[i\].type == GGUF_QUANT_F32) {/if (0) {/' fail
mut enc_f32      $N 's/"stt_model.perception.encoder.",$//' fail
mut a_log        $N 's/"ssm_a_log"/"ssm_a"/' fail
mut user_bos     $M 's/{"voicechat.token.user_bos", "^"}/{"voicechat.token.user_bos", "$"}/' fail
mut buffers      $M 's/size_t n = t->data_size \/ 8;/size_t n = t->data_size \/ 16;/' fail
mut ctx_left     $M 's/ENC "att_context_size.0"/ENC "att_context_size.1"/' fail
mut one_char     $T 's/return want \&\& n == want;/return want \&\& n >= want;/' fail
mut tok_type     $T 's/? TT_CONTROL : TT_USER_DEFINED;/? TT_USER_DEFINED : TT_CONTROL;/' fail
mut merges       $T 's/snprintf(mg\[i\], len, "%s %s", a, b);/snprintf(mg[i], len, "%s%s", a, b);/' fail
mut pads         $T 's/"\[PAD%d\]"/"[PAD%d"/' fail
mut rnnt_bytes   $T 's/GGUF_TYPE_UINT8, model, (uint64_t)len);/GGUF_TYPE_UINT8, model, (uint64_t)len - 1);/' fail
mut cfg_array    $H 's/v = jr_array_get(v, atoi(key));/v = NULL;/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
