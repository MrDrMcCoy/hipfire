#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# Start one hipfire serve profile by name. The profile is a shell
# environment file at:
#   ${XDG_CONFIG_HOME:-$HOME/.config}/hipfire/serve/<name>.env
#
# The systemd template passes only the instance name. This wrapper keeps
# the unit simple and lets a profile be edited without changing the unit.

set -eu

name=${1:-}
[ -n "$name" ] || {
    echo "usage: $0 <profile>" >&2
    exit 2
}

config_home=${XDG_CONFIG_HOME:-$HOME/.config}
profile="$config_home/hipfire/serve/$name.env"

[ -f "$profile" ] || {
    echo "missing serve profile: $profile" >&2
    exit 78
}

# The profile is trusted user configuration, not request input. Everything
# it defines must reach the daemon, so export the whole file: a plain
# `VAR=value` in a sourced file is a shell variable, not an env var.
set -a
. "$profile"
set +a

: "${HIPFIRE_MODEL:?HIPFIRE_MODEL is required in $profile}"
: "${HIPFIRE_MAX_SEQ:=262144}"
: "${HIPFIRE_TOPOLOGY_EP:=8}"
: "${HIPFIRE_BATCH:=1}"
: "${HIPFIRE_BIN:=$HOME/.hipfire/bin/hipfire}"
# 24,576 rows keeps every expert layer resident and prefills 4.6x faster
# than 4,096 rows on this route; the attach falls back by itself when a load
# cannot admit the larger chunk.
: "${HIPFIRE_PREFILL_CHUNK_ROWS:=24576}"
: "${HIPFIRE_OFFLOAD_EXEC:=pcie}"
: "${HIPFIRE_IDLE_TIMEOUT:=0}"
# The lock dir lives on tmpfs and is gone after a reboot; create it here so a
# unit start after boot does not fail on a missing lock directory.
: "${HIPFIRE_LOCK_DIR:=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/hipfire}"
mkdir -p "$HIPFIRE_LOCK_DIR"

export HIPFIRE_TOPOLOGY_EP
export HIPFIRE_SERVE_MULTI_SLOT=${HIPFIRE_SERVE_MULTI_SLOT:-0}
export HIPFIRE_EP_PEER_ALLREDUCE=${HIPFIRE_EP_PEER_ALLREDUCE:-0}
export HIPFIRE_EP_PEER_ALLREDUCE_DECODE=${HIPFIRE_EP_PEER_ALLREDUCE_DECODE:-0}
export HIPFIRE_QWEN4_EP_EXPERT_HOTSET=${HIPFIRE_QWEN4_EP_EXPERT_HOTSET:-0}
export HIPFIRE_QWEN4_QSA_WMMA_GATHER=${HIPFIRE_QWEN4_QSA_WMMA_GATHER:-1}
export HIPFIRE_PREFILL_CHUNK_ROWS
export HIPFIRE_OFFLOAD_EXEC
export HIPFIRE_LOCK_DIR
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM:-1}

exec "$HIPFIRE_BIN" serve \
    --model "$HIPFIRE_MODEL" \
    --max-seq "$HIPFIRE_MAX_SEQ" \
    --spec "${HIPFIRE_SPEC:-off}" \
    --continuous-batch-size "$HIPFIRE_BATCH" \
    --idle-timeout "$HIPFIRE_IDLE_TIMEOUT"
