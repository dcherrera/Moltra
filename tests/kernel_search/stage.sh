#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Stage this Pantheon checkout + a foundry checkout on a scheduler box as the job user, under
# <work>/src-<pantheon>-<foundry>/{Pantheon,foundry}. Builds are --ops scheduler jobs
# (build_job.sh); nothing is compiled here.
#   tests/kernel_search/stage.sh            env: FOUNDRY (checkout), HOST (bank), WORK
set -eu
cd "$(dirname "$0")/../.."
FOUNDRY=${FOUNDRY:-$HOME/TeamIDE/dcherrera/foundry-aimath-ks}
HOST=${HOST:-bank}
WORK=${WORK:-/var/lib/argus-work/aimath-ks}
rev() { echo "$(git -C "$1" rev-parse --short=8 HEAD)$(git -C "$1" diff --quiet HEAD || echo d)"; }
SRC=src-$(rev .)-$(rev "$FOUNDRY")
STAGE=aimath-ks-stage
ssh "$HOST" "mkdir -p $STAGE/Pantheon $STAGE/foundry"
git ls-files -co --exclude-standard > build/ks/stage_pantheon.list
git -C "$FOUNDRY" ls-files -co --exclude-standard > build/ks/stage_foundry.list
rsync -a --delete --files-from=build/ks/stage_pantheon.list ./ "$HOST:$STAGE/Pantheon/"
rsync -a --delete --files-from=build/ks/stage_foundry.list "$FOUNDRY/" "$HOST:$STAGE/foundry/"
ssh "$HOST" "sudo mkdir -p $WORK/$SRC $WORK/out && sudo rsync -a --delete $STAGE/ $WORK/$SRC/ &&
    sudo chown -R argusjob:argusjob $WORK && sudo ls $WORK/$SRC"
echo "staged $HOST:$WORK/$SRC"
