#!/bin/bash
# Red-proof for tests/test_rife_interp: each mutant breaks src/models/rife_model.c (pn_interp_frames, the
# Head cache) or src/models/rife_cli.c (moltra interpolate) in a copy linked ahead of libmoltra.a; the
# test must fail on every one (the control mutant changes nothing and must pass). Run from the repo root
# after `make [VARS] tests/test_rife_interp`, with the same VARS: FOUNDRY=<foundry> bash tests/rife_interp_mutants.sh [VARS]
# RIFE_MUT_ONLY="name ..." runs only those mutants (the die gate runs the die ones; the rest run on a CPU box).
set -u
ulimit -u $(($(ps -A | wc -l) + 200))
F=${FOUNDRY:-foundry}
VARS=("$@")
D=build/scratch/rife_interp_mutants
mkdir -p "$D"
fail=0
ONLY=${RIFE_MUT_ONLY:-}  # space-separated mutant names to run (all when empty)
mut() {  # file name sed-expression expect(pass|fail)
    case " $ONLY " in "  " | *" $2 "*) ;; *) return ;; esac
    sed "$3" "src/models/$1" > "$D/$1"
    if [ "$4" = fail ] && cmp -s "src/models/$1" "$D/$1"; then echo "$2: not applied"; fail=1; return; fi
    cp src/models/rife_model.h src/models/rife_cli.h src/models/rife.h src/models/rife_load.h src/models/rife_arch.h \
       src/models/rife_ops_cuda.h "$D/"
    rm -f tests/test_rife_interp
    make -s ${VARS[@]+"${VARS[@]}"} FOUNDRY="$F" RIFE_INTERP_MUT="$D/$1" tests/test_rife_interp > "$D/make.txt" 2>&1 \
        || { echo "$2: does not build"; tail -5 "$D/make.txt"; fail=1; return; }
    if ./tests/test_rife_interp > "$D/run.txt" 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$4" ]; then echo "$2: $got (ok)"; else echo "$2: $got, expected $4"; fail=1; fi
}
M=rife_model.c
mut $M control   's/x/x/' pass
mut $M arch      's/model->config.arch != PN_ARCH_RIFE || //' fail
mut $M key_hit   's/if (m->key\[slot\] && memcmp(m->key\[slot\], rgb, n) == 0)/if (0)/' fail
mut $M shift     's/ \&\& m->key\[1\] \&\& memcmp(m->key\[1\], o->rgb0, n) == 0) {/ \&\& 0) {/' fail
mut $M net_shift 's/^        pn_rife_net_shift(m->net);$//' fail
mut $M key_copy  's/m->key\[slot\] = malloc(n);/m->key[slot] = NULL;/' fail
mut $M channels  's/rgb\[3 \* i + (size_t)c\] \/ 255.0f/rgb[3 * i + (size_t)(2 - c)] \/ 255.0f/' fail
mut $M norm      's/ \/ 255.0f;/ \/ 256.0f;/' fail
mut $M round     's/\* 255.0f + 0.5f;/* 255.0f;/' fail
mut $M t_low     's/o->times\[i\] > 0.0f/o->times[i] >= 0.0f/' fail
mut $M t_high    's/o->times\[i\] < 1.0f/o->times[i] <= 1.0f/' fail
mut $M n_times   's/if (o->n_times < 1)/if (o->n_times < 0)/' fail
mut $M side      's/o->height > PN_RIFE_MAX_SIDE)/o->height > PN_RIFE_MAX_SIDE + 1)/' fail
mut $M half      's/ \&\& o->scale != 0.5f//' fail
mut $M net_scale 's/ \&\& m->scale == scale//' fail
mut $M cancel    's/on_frame(i, o->times\[i\], m->rgb, user) != 0/on_frame(i, o->times[i], m->rgb, user) \&\& 0/' fail
mut $M frames    's/^        m->frames++;$//' fail
mut $M spf       's/m->s_per_frame = (now_s() - t0) \/ made;/m->s_per_frame = 0;/' fail
mut $M busy_on   's/^    set_busy(m, 1);$//' fail
mut $M busy_off  's/^    set_busy(m, 0);$//' fail
case " ${VARS[*]-} " in *" USE_CUDA=1 "*)  # the die path (test_die)
    mut $M die_skip  's/    if (die >= 0 \&\& to_die(m, die, err, err_cap) != 0)/    if (0)/' fail
    mut $M die_wts   's/        m->t\[i\] = m->dev_w\[i\];//' fail
    mut $M die_resident 's/    return m->cuda != NULL;/    return 0;/' fail ;;
esac
C=rife_cli.c
mut $C control   's/x/x/' pass
mut $C spacing   's/(float)(i + 1) \/ (float)(n + 1)/(float)(i + 1) \/ (float)n/' fail
mut $C naming    's/frame_%02d.png", k->dir, i + 1)/frame_%02d.png", k->dir, i)/' fail
mut $C exclusive 's/(n > 0) == (times_s != NULL)/!(n > 0) \&\& !times_s/' fail
mut $C mismatch  's/w0 != w1 || h0 != h1/0/' fail
rm -f tests/test_rife_interp build/scratch/rife_interp_mut.o
make -s ${VARS[@]+"${VARS[@]}"} FOUNDRY="$F" tests/test_rife_interp > /dev/null 2>&1 || { echo "clean rebuild failed"; fail=1; }
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
