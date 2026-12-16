#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tests/local/p2p_mutations.sh — proves test_local_p2p_unit can fail (TensorSwarm Phase 7):
# each mutation breaks one rule in a copy of the tree under build/mut/p2p and the test
# must go red. Run from the repo root: sh tests/local/p2p_mutations.sh [FOUNDRY=<path>]
# (a few minutes; the copy dodges make 3.81 skipping same-second edits).
set -u
ROOT=$(pwd)
MUT="$ROOT/build/mut/p2p"
FOUNDRY_ARG=${1:-}
if [ -z "$FOUNDRY_ARG" ] && [ ! -e "$ROOT/foundry" ]; then
    FOUNDRY_ARG="FOUNDRY=$(cd "$ROOT/.." && pwd)/foundry"
fi
pass=0
fail=0

# mutate <name> <file> <perl substitution> [<file 2> <substitution 2>]: red = good.
mutate() {
    rm -rf "$MUT"
    mkdir -p "$MUT"
    cp -R "$ROOT/src" "$ROOT/include" "$ROOT/tests" "$ROOT/Makefile" "$MUT/"
    rm -f "$MUT/tests/test_local_p2p_unit"   # copied with a fresh mtime: make would skip it
    [ -e "$ROOT/foundry" ] && ln -s "$ROOT/foundry" "$MUT/foundry"
    if ! perl -0pi -e "$3" "$MUT/$2" || cmp -s "$ROOT/$2" "$MUT/$2" ||
       { [ $# -ge 5 ] && { ! perl -0pi -e "$5" "$MUT/$4" || cmp -s "$ROOT/$4" "$MUT/$4"; }; }; then
        echo "MUTATION NOT APPLIED: $1"
        fail=$((fail + 1))
        return
    fi
    if ! (cd "$MUT" && make -j4 $FOUNDRY_ARG tests/test_local_p2p_unit > build.log 2>&1); then
        echo "BUILD FAILED: $1 (see $MUT/build.log)"
        fail=$((fail + 1))
        return
    fi
    if (cd "$MUT" && ./tests/test_local_p2p_unit > run.log 2>&1); then
        echo "SURVIVED: $1"
        fail=$((fail + 1))
    else
        echo "red: $1"
        pass=$((pass + 1))
    fi
    # a fake seed child a broken stop left behind (this script started it)
    pids="$MUT/build/test_local/p2p_unit/seed.pid.all"
    [ -f "$pids" ] && kill $(cat "$pids") 2>/dev/null
}

mutate "box trusts the child's sha256" src/local/downloader.c \
    's/pn_model_store_file_size\(out\) != f->size \|\| verify_part\(out, f, err, sizeof\(err\)\) != 0/pn_model_store_file_size(out) != f->size/'
mutate "failed P2P leaves its parts" src/local/downloader.c \
    's/(static void drop_p2p_parts\(const char \*out\)\n\{\n)/$1    return;\n/'
mutate "P2P without a root" src/local/downloader.c \
    's/cfg->p2p->tswarm\[0\] && f->root\[0\]/cfg->p2p->tswarm[0]/' \
    src/local/tswarm_runner.c 's/if \(!cfg->tswarm\[0\] \|\| !f->root\[0\]\)/if (!cfg->tswarm[0])/'
mutate "web seed even when the .ingot is smaller" src/local/downloader.c \
    's/peers_only \? NULL : url/url/'
mutate "no --root to the child" src/local/tswarm_runner.c \
    's/    argv\[n\+\+\] = "--root";\n    argv\[n\+\+\] = \(char \*\)f->root;\n//'
mutate "public DHT when LAN only" src/local/tswarm_runner.c \
    's/    if \(!cfg->public_dht\)\n        argv\[\(\*n\)\+\+\] = "--no-dht";\n//'
mutate "progress lines ignored" src/local/tswarm_runner.c \
    's/"progress %llu %llu"/"progres %llu %llu"/'
mutate "seeder never restarts" src/local/tswarm_seeder.c \
    's/same = strcmp\(s->found\[i\], s->serving\[i\]\) == 0;/same = true;/; s/bool same = s->pid > 0 && n == s->n_serving;/bool same = s->pid > 0;/'
mutate "seeder stop leaves the child" src/local/tswarm_seeder.c \
    's/    kill\(s->pid, SIGTERM\);\n    while \(waitpid\(s->pid, NULL, 0\) < 0 && errno == EINTR\) \{\}\n//'
mutate "seeder serves files not installed" src/local/tswarm_seeder.c \
    's/ &&\n                pn_model_store_file_size\(paths\[n\]\) == f->size\)/)/'
mutate "short root accepted" src/local/catalog_manifest.c \
    's/if \(f->root\[0\] && strlen\(f->root\) != 64\)/if (0)/'

echo "p2p mutations: $pass red, $fail not red"
[ "$fail" -eq 0 ]
