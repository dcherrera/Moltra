#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# A CC for make that compiles each C source twice: first with gcc (default gcc-15, Ubuntu 26.04's
# compiler) to assembly only, with the same flags, to catch what gcc refuses and clang does not;
# then the real compiler does the build. Assembly only: Homebrew gcc's assembler step fails on
# new macOS.
#
#   make CC=scripts/gcc_shadow_cc.sh ...      # scripts/pre_pr_check.sh runs it
#
# Env: SHADOW_GCC (default gcc-15), SHADOW_CC (the real compiler, default cc),
#      SHADOW_CACHE (default build/gcc-shadow): a source passes once per flag set until it or a
#      header it includes changes. SHADOW_EXTRA: flags for the gcc pass only (e.g. -Werror).
#      SHADOW_LOG: a file each refusal is appended to. SHADOW_ONLY=1: the gcc pass only, no build
#      (make -B -k in a scratch tree: every source once, judged by SHADOW_LOG, not make's exit);
#      a compile's -o object is written empty, so archive and link steps after it still run.
# `--version` answers as gcc, so Makefile compiler checks see what a Linux build sees.
set -u

gcc=${SHADOW_GCC:-gcc-15}
real=${SHADOW_CC:-cc}

for a in "$@"; do
    case $a in --version|-dumpversion|-dumpfullversion) exec "$gcc" "$@" ;; esac
done

# The gcc pass's flags: everything but outputs, dependency files, link inputs and sources.
flags=() srcs=() i=0 args=("$@") n=$#
while [ $i -lt $n ]; do
    a=${args[$i]}
    case $a in
        -o|-MF|-MT|-MQ|-framework|-arch) i=$((i + 2)); continue ;;
        -I|-isystem|-iquote|-include|-D|-U|-x) flags+=("$a" "${args[$((i + 1))]}"); i=$((i + 2)); continue ;;
        -c|-S|-E|-MD|-MMD|-MP|-shared|-rdynamic|-fobjc-arc|-l*|-L*|-Wl,*|-fsanitize*) ;;
        *.c) srcs+=("$a") ;;
        *.o|*.a|*.so|*.dylib|*.m|*.mm|*.cpp|*.cc|*.cu) ;;
        *) flags+=("$a") ;;
    esac
    i=$((i + 1))
done

if [ ${#srcs[@]} -gt 0 ]; then
    command -v "$gcc" >/dev/null || { echo "gcc_shadow_cc: no $gcc (brew install gcc)" >&2; exit 2; }
    cache=${SHADOW_CACHE:-build/gcc-shadow}
    mkdir -p "$cache"
    sysroot=()
    if [ "$(uname -s)" = Darwin ]; then
        # Linux's PATH_MAX (4096; macOS has 1024): gcc sizes path buffers as the Linux build does,
        # so its truncation checks give the Linux build's verdicts.
        lim=$cache/linux_limits.h
        if [ ! -f "$lim" ]; then
            printf '#include <limits.h>\n#undef PATH_MAX\n#define PATH_MAX 4096\n' > "$lim.$$"
            mv "$lim.$$" "$lim"
        fi
        sysroot=(-isysroot "$(xcrun --show-sdk-path)" -include "$lim")
    fi
    extra=(${SHADOW_EXTRA:-})
    bad=0
    for s in "${srcs[@]}"; do
        key=$(printf '%s\n' "$PWD" "$s" ${sysroot[@]+"${sysroot[@]}"} ${flags[@]+"${flags[@]}"} ${extra[@]+"${extra[@]}"} | shasum | cut -c1-40)
        stamp=$cache/$key
        if [ -f "$stamp.ok" ] && [ -f "$stamp.deps" ]; then
            fresh=1
            while read -r dep; do
                [ -n "$dep" ] && [ "$dep" -nt "$stamp.ok" ] && { fresh=0; break; }
            done < "$stamp.deps"
            [ $fresh = 1 ] && continue
        fi
        if ! "$gcc" ${sysroot[@]+"${sysroot[@]}"} ${flags[@]+"${flags[@]}"} ${extra[@]+"${extra[@]}"} -S "$s" -o /dev/null -MD -MF "$stamp.d" 2> "$stamp.log"; then
            { echo "gcc_shadow_cc: $gcc refuses $s:"; grep -v 'all warnings being treated as errors' "$stamp.log"; } |
                tee -a "${SHADOW_LOG:-/dev/null}" >&2
            bad=1
            continue
        fi
        if [ -s "$stamp.log" ]; then
            cat "$stamp.log" >&2   # warnings that are not errors: show them, pass
        fi
        # One dependency per line (the .d's continuation lines, first target dropped).
        sed -e 's/\\$//' -e 's/^[^:]*: *//' "$stamp.d" | tr ' ' '\n' | grep -v '^$' | grep -v ':$' > "$stamp.deps.tmp"
        mv "$stamp.deps.tmp" "$stamp.deps"
        rm -f "$stamp.d"
        touch "$stamp.ok"
    done
    [ $bad = 0 ] || exit 1
fi

if [ "${SHADOW_ONLY:-}" = 1 ]; then
    obj='' compile=0 i=0
    while [ $i -lt $n ]; do
        case ${args[$i]} in
            -c) compile=1 ;;
            -o) obj=${args[$((i + 1))]:-} ;;
        esac
        i=$((i + 1))
    done
    if [ $compile = 1 ] && [ -n "$obj" ] && [ "$obj" != /dev/null ]; then
        mkdir -p "$(dirname "$obj")" && : > "$obj"
    fi
    exit 0
fi
exec "$real" "$@"
