#!/usr/bin/env bash
# Measure and optionally push the Codeberg mirror under its 1 GiB quota.
#
# Codeberg rejects a repository that grows past 1 GiB. The GitHub fork's
# object database is about 1.3 GiB only because it mirrors every upstream
# work branch. `master` and its merged release tags bundle to about
# 276 MiB (measured 2026-12-04), so that is the set to mirror.
#
# Usage:
#   scripts/fork/mirror-codeberg.sh [--push] [REMOTE] [BRANCH]
#
#   REMOTE  git remote for Codeberg (default: codeberg)
#   BRANCH  branch to mirror (default: master)
#   --push  push BRANCH and the tags merged into it
#
# Without --push the script only measures. It exits 2 when the bundle
# exceeds the quota or the safety margin, and 0 when the push is clear.
# The push runs only after the bundle passes, so a large branch can not
# exhaust the quota by surprise.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

readonly QUOTA_BYTES=$((1024 * 1024 * 1024))
# Leave room for the repository's non-object files and future objects.
readonly SAFETY_PERCENT=90
readonly MAX_BYTES=$((QUOTA_BYTES * SAFETY_PERCENT / 100))
readonly MIB=$((1024 * 1024))

push=0
args=()

for arg in "$@"; do
    case "$arg" in
        --push) push=1 ;;
        -h|--help)
            echo "usage: $0 [--push] [REMOTE] [BRANCH]" >&2
            exit 2
            ;;
        -*) echo "unknown flag: $arg" >&2; exit 2 ;;
        *) args+=("$arg") ;;
    esac
done

remote=${args[0]:-codeberg}
branch=${args[1]:-master}

if ! git rev-parse --verify --quiet "refs/heads/$branch" >/dev/null; then
    echo "no local branch '$branch'" >&2
    exit 2
fi

if (( push )); then
    url=$(git remote get-url "$remote" 2>/dev/null) || {
        echo "missing remote '$remote'; add the Codeberg remote first" >&2
        exit 2
    }
    if [[ "$url" != *codeberg.org* ]]; then
        echo "remote '$remote' is not Codeberg ($url); refusing to push" >&2
        exit 2
    fi
fi

tmp=$(mktemp "${TMPDIR:-/tmp}/hipfire-mirror.XXXXXX.bundle") || exit 2
trap 'rm -f "$tmp"' EXIT

tags=()
while IFS= read -r tag; do
    [[ -n "$tag" ]] && tags+=("$tag")
done < <(git tag --merged "refs/heads/$branch")

echo "== bundle $branch and ${#tags[@]} merged tag(s) =="
if ! git bundle create "$tmp" "$branch" "${tags[@]}"; then
    echo "bundle failed; nothing was pushed" >&2
    exit 2
fi

bytes=$(wc -c < "$tmp")
echo "bundle: $((bytes / MIB)) MiB of the ${SAFETY_PERCENT}% guard" \
    "($((MAX_BYTES / MIB)) MiB of the $((QUOTA_BYTES / MIB)) MiB quota)"

if (( bytes > MAX_BYTES )); then
    echo "over the safety margin; do not push this branch" >&2
    exit 2
fi

if (( ! push )); then
    echo "within the quota; run with --push to mirror $branch to $remote"
    exit 0
fi

echo "== push $branch and ${#tags[@]} tag(s) to $remote =="
if git push "$remote" "$branch" "${tags[@]}"; then
    echo "mirrored $branch to $remote"
else
    echo "push failed; check the Codeberg quota and the remote" >&2
    exit 2
fi
