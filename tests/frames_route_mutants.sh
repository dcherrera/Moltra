#!/bin/bash
# Red-proof for tests/test_frames_request and tests/test_openai_frames: each mutant breaks a copy of
# src/serve/frames_request.c or src/serve/openai_frames.c, built in place of the original
# (FRAMES_REQUEST_SRC / FRAMES_ROUTE_SRC); the test must fail on every one (the control mutant
# changes nothing and must pass). Run from the repo root (same make variables as the build):
#   FOUNDRY=<foundry> bash tests/frames_route_mutants.sh
set -u
ulimit -u $(($(ps -A | wc -l) + 200))
F=${FOUNDRY:-foundry}
D=build/scratch/frames_route_mutants
mkdir -p "$D"
fail=0
mut() {  # file test name sed-expression expect(pass|fail)
    local file=$1 test=$2 name=$3 expr=$4 want=$5 var
    sed "$expr" "src/serve/$file" > "$D/$file"
    if [ "$want" = fail ] && cmp -s "src/serve/$file" "$D/$file"; then echo "$name: not applied"; fail=1; return; fi
    [ "$file" = frames_request.c ] && var=FRAMES_REQUEST_SRC || var=FRAMES_ROUTE_SRC
    rm -f "tests/$test"
    make -s FOUNDRY="$F" "$var=$D/$file" "tests/$test" > "$D/make.txt" 2>&1 \
        || { echo "$name: does not build"; tail -5 "$D/make.txt"; fail=1; return; }
    if "./tests/$test" > "$D/run.txt" 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$want" ]; then echo "$name: $got (ok)"; else echo "$name: $got, expected $want"; fail=1; fi
}
Q=frames_request.c
T=test_frames_request
mut $Q $T control  's/x/x/' pass
mut $Q $T t_high   's/v < 1\.0/v <= 1.0/g' fail
mut $Q $T t_low    's/v > 0\.0/v >= 0.0/g' fail
mut $Q $T both     's/has_times != 0 \&\& has_n != 0/0/' fail
mut $Q $T spacing  's/(float)(req->n_times + 1)/(float)req->n_times/' fail
mut $Q $T scale    's/scale != 1\.0 \&\& scale != 0\.5/0/' fail
mut $Q $T format   's/strcmp(text, "b64_json") != 0/0/' fail
mut $Q $T side     's/hw > (uint32_t)max_side || hh > (uint32_t)max_side/0/' fail
mut $Q $T mismatch 's/w1 != out->width || h1 != out->height/0/' fail
mut $Q $T head     's/if (timings->head_s >= 0\.0)/if (1)/' fail
R=openai_frames.c
T=test_openai_frames
mut $R $T control  's/x/x/' pass
mut $R $T lock     '/^    pthread_mutex_lock(t->lock);$/d; /^    pthread_mutex_unlock(t->lock);$/d' fail
mut $R $T alive    's/if (!j->gone \&\& !hs_client_alive(j->fd))/if (0)/' fail
mut $R $T cap      's/g_queue\[found\].in_flight < cap/1/' fail
mut $R $T leave    's/g_queue\[i\].in_flight--;/;/' fail
mut $R $T b64_free 's/free(j->frames\[i\].b64);/;/' fail
mut $R $T progress 's/^                fr_progress(j);$/                ;/' fail
mut $R $T sse_err  's/    if (!j->opened) {/    if (1) {/' fail
mut $R $T caps     's/if (!oai_frames_model_interpolates(target->model) || /if (/' fail
mut $R $T max_side 's/be->max_side ? be->max_side(target->model) : 0/0/' fail
mut $R $T cancel   's/finish = "cancelled";/finish = "stop";/' fail
mut $R $T refusal  's/rc == PN_FRAMES_EINVALID/rc == 99/' fail
mut $R $T retry    's/Retry-After: 1/Retry-After: 2/' fail
rm -f tests/test_frames_request tests/test_openai_frames
make -s FOUNDRY="$F" tests/test_frames_request tests/test_openai_frames > /dev/null 2>&1 \
    || { echo "clean rebuild failed"; fail=1; }
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
