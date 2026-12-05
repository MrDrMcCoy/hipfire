#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# State checks and a bounded reset path for an 8× R9700 serve.
# This is not a substitute for a healthy kernel: report busiest state after
# the owner exited, and do not hard-fail on unmeasured kernel parameters.

set -eu

mode=check
case ${1:-} in
    --check) mode=check ;;
    --reset) mode=reset ;;
    --dry-run) mode=dry-run ;;
    -h|--help)
        sed -n '2,12p' "$0"
        exit 0
        ;;
    *) echo "usage: $0 [--check|--reset|--dry-run]" >&2; exit 2 ;;
esac

GPUS=${HIPFIRE_GPUS:-8}
MIN_HEADROOM=${HIPFIRE_MIN_GPU_HEADROOM_MB:-0}
SETTLE_SECS=${HIPFIRE_GPU_SETTLE_SECS:-2}
ROCM_SMI=${ROCM_SMI:-rocm-smi}
SUDO=${SUDO:-sudo}

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/hipfire-guard.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM HUP

fail() {
    printf 'hipfire guard: %s\n' "$*" >&2
    exit 1
}

warn() {
    printf 'hipfire guard: warning: %s\n' "$*" >&2
}

need_reset() {
    printf 'hipfire guard: %s\n' "$*" >&2
    exit 75
}

# A busy GPU with a live serve process belongs to that process. Do not reset.
# The serve command can spawn a `daemon` child; a stale child outlives a
# manual kill and still holds VRAM at 0% use. Match it by its executable
# path, not by its generic name.
live_serve() {
    pgrep -f 'hipfire (serve|run)( |$)' >/dev/null 2>&1 && return 0
    for exe in /proc/[0-9]*/exe; do
        target=$(readlink "$exe" 2>/dev/null) || continue
        case $target in
            */.hipfire/*|*/hipfire/*|*/hipfire-daemon) return 0 ;;
        esac
    done
    return 1
}

read_gpu_csv() {
    "$ROCM_SMI" --showuse --csv >"$tmpdir/use.csv" 2>/dev/null ||
        fail "rocm-smi --showuse failed"
    "$ROCM_SMI" --showproductname --csv >"$tmpdir/product.csv" 2>/dev/null ||
        fail "rocm-smi --showproductname failed"
    "$ROCM_SMI" --showtopoaccess --csv >"$tmpdir/access.csv" 2>/dev/null ||
        fail "rocm-smi --showtopoaccess failed"
}

count_gpus() {
    awk -F, '$1 ~ /^card[0-9]+$/ { n++ } END { print n+0 }' "$tmpdir/use.csv"
}

check_topology() {
    [ "$(count_gpus)" -eq "$GPUS" ] ||
        fail "expected $GPUS GPUs, found $(count_gpus)"

    awk -F, '
        $1 ~ /^card[0-9]+$/ {
            n++
            if ($NF != "gfx1201") {
                printf "%s is %s\n", $1, $NF > "/dev/stderr"
                bad=1
            }
        }
        END { exit bad }
    ' "$tmpdir/product.csv" ||
        fail "every GPU must be gfx1201"

    pairs=$(awk '/Link accessibility/ && /True/ { n++ }
        END { print n+0 }' "$tmpdir/access.csv")
    expected=$((GPUS * (GPUS - 1) / 2))
    [ "$pairs" -eq "$expected" ] ||
        fail "peer access pairs: expected $expected, found $pairs"
}

check_kernel_line() {
    cmdline=$(tr ' ' '\n' </proc/cmdline)

    lockup=$(printf '%s\n' "$cmdline" |
        sed -n 's/^amdgpu\.lockup_timeout=//p' | tail -1)
    case ${lockup:-} in
        ''|*[!0-9]*)
            warn "amdgpu.lockup_timeout is unset or not a number;" \
                "unproven lever, not a gate"
            ;;
        *)
            [ "$lockup" -ge 60000 ] ||
                warn "amdgpu.lockup_timeout=$lockup is below 60000 ms;" \
                    "unproven lever"
            ;;
    esac

    mes=$(printf '%s\n' "$cmdline" |
        sed -n 's/^amdgpu\.mes_watchdog_mode=//p' | tail -1)
    [ "${mes:-0}" = "2" ] ||
        warn "amdgpu.mes_watchdog_mode=${mes:-unset} is not 2;" \
            "unproven lever"

    recovery=$(cat /sys/module/amdgpu/parameters/gpu_recovery 2>/dev/null ||
        printf 'unknown')
    [ "$recovery" = "1" ] ||
        warn "amdgpu.gpu_recovery=$recovery is not 1;" \
            "a recovery choice, not a measured fix"
}

check_memlock() {
    # 256k QSA workspaces and the pinned PLE table need a large locked
    # limit. 8 MiB is the shell default on this host, and a user
    # service can only raise it if the user manager's hard limit is higher.
    # Warn rather than gate: start may still work from a login shell.
    limit=$(ulimit -l)
    if [ "$limit" = "unlimited" ]; then
        return 0
    fi
    case $limit in
        ''|*[!0-9]*) warn "memlock limit is $limit; cannot compare to 4 GiB" ;;
        *)
            [ "$limit" -ge 4194304 ] ||
                warn "memlock limit is ${limit} KiB; start may fail"
            ;;
    esac
}

busy_gpus() {
    awk -F, '
        $1 ~ /^card[0-9]+$/ {
            idx=$1
            sub(/^card/, "", idx)
            use=$2 + 0
            if (use > 0) print idx, use
        }
    ' "$tmpdir/use.csv"
}

print_busy() {
    while read -r idx use; do
        [ -n "${idx:-}" ] || continue
        printf 'GPU %s busy at %s%%\n' "$idx" "$use"
    done
}

reset_gpu() {
    idx=$1
    if [ "$mode" = "dry-run" ]; then
        printf 'would reset GPU %s\n' "$idx"
        return 0
    fi
    if "$SUDO" -n "$ROCM_SMI" -d "$idx" --gpureset >/dev/null 2>&1; then
        printf 'reset GPU %s\n' "$idx" >&2
        return 0
    fi
    printf 'cannot reset GPU %s: no passwordless root\n' "$idx" >&2
    return 1
}

read_gpu_csv

if [ "$mode" = "check" ]; then
    check_topology
    check_kernel_line
    check_memlock
fi

if live_serve; then
    [ "$mode" = "reset" ] &&
        need_reset "a serve process is alive; refusing to reset"
    printf 'hipfire guard: serve process is alive\n'
    exit 0
fi

sleep "$SETTLE_SECS"
read_gpu_csv
busy=$(busy_gpus)
if [ -z "$busy" ]; then
    [ "$mode" = "check" ] && printf 'hipfire guard: all %s GPUs idle\n' "$GPUS"
    exit 0
fi

printf 'hipfire guard: busy GPUs after owner exit\n' >&2
printf '%s\n' "$busy" | print_busy >&2

case $mode in
    check)
        printf 'run %s --check after a reboot or reset\n' "$0" >&2
        exit 75
        ;;
    dry-run|reset)
        while read -r idx use; do
            [ -n "${idx:-}" ] || continue
            reset_gpu "$idx" || need_reset \
                "reboot the host, then run $0 --check"
        done <<EOF
$busy
EOF
        [ "$mode" = "dry-run" ] && {
            printf 'hipfire guard: dry run; reset not verified\n'
            exit 0
        }
        ;;
esac

if [ "$mode" = "reset" ]; then
    sleep "$SETTLE_SECS"
    read_gpu_csv
    busy=$(busy_gpus)
    [ -z "$busy" ] ||
        need_reset "GPUs still busy after reset; reboot the host"
fi

printf 'hipfire guard: all %s GPUs idle\n' "$GPUS"
