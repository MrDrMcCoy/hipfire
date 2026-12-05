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

# The profile is trusted user configuration, not request input.
. "$profile"

: "${HIPFIRE_MODEL:?HIPFIRE_MODEL is required in $profile}"
: "${HIPFIRE_MAX_SEQ:=262144}"
: "${HIPFIRE_TOPOLOGY_EP:=8}"
: "${HIPFIRE_SWAP_HOST_BYTES:=100000000000}"
: "${HIPFIRE_SWAP_DISK_BYTES:=2000000000000}"
: "${HIPFIRE_BATCH:=8}"
: "${HIPFIRE_SWAP_DIR:=/var/tmp/hipfire-swap}"
: "${HIPFIRE_BIN:=$HOME/.hipfire/bin/hipfire}"
: "${HIPFIRE_PREFILL_CHUNK_ROWS:=4096}"
: "${HIPFIRE_OFFLOAD_EXEC:=pcie}"
: "${HIPFIRE_MULTI_SLOT_MAX_SESSIONS:=8}"
: "${HIPFIRE_MULTI_SLOT_TTL_SECS:=3600}"

export HIPFIRE_TOPOLOGY_EP
export HIPFIRE_EP_PEER_ALLREDUCE=${HIPFIRE_EP_PEER_ALLREDUCE:-0}
export HIPFIRE_EP_PEER_ALLREDUCE_DECODE=${HIPFIRE_EP_PEER_ALLREDUCE_DECODE:-0}
export HIPFIRE_QWEN4_EP_EXPERT_HOTSET=${HIPFIRE_QWEN4_EP_EXPERT_HOTSET:-0}
export HIPFIRE_PREFILL_CHUNK_ROWS
export HIPFIRE_OFFLOAD_EXEC
HIPFIRE_SERVE_MULTI_SLOT_MAX_SESSIONS=$HIPFIRE_MULTI_SLOT_MAX_SESSIONS
export HIPFIRE_SERVE_MULTI_SLOT_MAX_SESSIONS
HIPFIRE_SERVE_MULTI_SLOT_SESSION_TTL_SECS=$HIPFIRE_MULTI_SLOT_TTL_SECS
export HIPFIRE_SERVE_MULTI_SLOT_SESSION_TTL_SECS
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM:-1}

exec "$HIPFIRE_BIN" serve \
    --model "$HIPFIRE_MODEL" \
    --max-seq "$HIPFIRE_MAX_SEQ" \
    --spec off \
    --multi-slot-paged \
    --swap-host-bytes "$HIPFIRE_SWAP_HOST_BYTES" \
    --swap-disk-bytes "$HIPFIRE_SWAP_DISK_BYTES" \
    --swap-dir "$HIPFIRE_SWAP_DIR" \
    --continuous-batch-size "$HIPFIRE_BATCH"
