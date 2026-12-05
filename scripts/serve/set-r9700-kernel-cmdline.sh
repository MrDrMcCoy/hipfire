#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
#
# Set the kernel command line for the 8× R9700 serve host and regenerate
# the boot entry. Run as root, then reboot. This is a host-level change,
# so it edits /etc/kernel/cmdline rather than a service unit.

set -eu

[ "$(id -u)" -eq 0 ] || {
    echo "run as root" >&2
    exit 77
}

cmdline_file=/etc/kernel/cmdline
[ -f "$cmdline_file" ] || {
    echo "missing $cmdline_file" >&2
    exit 1
}

tmp=$(mktemp "$cmdline_file.XXXXXX")
trap 'rm -f "$tmp"' EXIT INT TERM HUP

queue=amdgpu.queue_preemption_timeout_ms
lockup=amdgpu.lockup_timeout
sed \
    -e 's/amdgpu\.gpu_recovery=[^ ]*/amdgpu.gpu_recovery=1/' \
    -e 's/amdgpu\.mes_watchdog_mode=[^ ]*/amdgpu.mes_watchdog_mode=2/' \
    -e "s/$queue=[^ ]*/$queue=60000/" \
    -e "s/$lockup=[^ ]*/$lockup=60000/" \
    "$cmdline_file" >"$tmp"

for param in \
    amdgpu.gpu_recovery=1 \
    amdgpu.mes_watchdog_mode=2 \
    amdgpu.queue_preemption_timeout_ms=60000 \
    amdgpu.lockup_timeout=60000
do
    grep -q " ${param%%=*}=[^ ]*" "$tmp" ||
        printf ' %s' "$param" >>"$tmp"
done

chmod --reference="$cmdline_file" "$tmp"
chown --reference="$cmdline_file" "$tmp"

backup="$cmdline_file.bak.$(date +%Y%m%d%H%M%S)"
cp -a "$cmdline_file" "$backup"
mv "$tmp" "$cmdline_file"

echo "wrote $cmdline_file (backup: $backup)" >&2
cat "$cmdline_file" >&2

kernel=$(uname -r)
image="/boot/vmlinuz-$kernel"
if [ ! -f "$image" ]; then
    echo "missing $image; update the boot entry by hand" >&2
    exit 1
fi

kernel-install add "$kernel" "$image"
echo "boot entry updated; reboot to apply" >&2
