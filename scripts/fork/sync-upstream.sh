#!/usr/bin/env bash
# Fast-forward the fork's mirror branches to upstream.
#
# The fork keeps `master` and `beta` byte-identical to upstream so either
# line can be pulled with no merge. Fork work lives on `fork/*` branches
# and never lands on a mirror branch; see docs/FORKING.md.
#
# Usage:
#   scripts/fork/sync-upstream.sh [--check] [--ff-only] [BRANCH...]
#
#   BRANCH...  mirror branches to inspect (default: master beta)
#   --check    fetch, then exit 1 when a mirror is behind or has commits
#              of its own
#   --ff-only  fast-forward the mirror; refuse a branch with local commits
#
# The script never merges, rebases, or pushes. It refuses to touch a
# mirror branch that has local commits, because that branch stopped being
# a mirror.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

readonly UPSTREAM_REMOTE=upstream
readonly UPSTREAM_URL=https://github.com/warpfront/hipfire.git

check_only=0
ff_only=0
branches=()

usage() {
    echo "usage: $0 [--check] [--ff-only] [BRANCH...]" >&2
    exit 2
}

# A branch checked out in another worktree must not move under it.
branch_checked_out_elsewhere() {
    local want="refs/heads/$1" line
    while IFS= read -r line; do
        [[ "$line" == "branch $want" ]] && return 0
    done < <(git worktree list --porcelain 2>/dev/null)
    return 1
}

for arg in "$@"; do
    case "$arg" in
        --check) check_only=1 ;;
        --ff-only) ff_only=1 ;;
        -h|--help) usage ;;
        -*) echo "unknown flag: $arg" >&2; usage ;;
        *) branches+=("$arg") ;;
    esac
done

if (( check_only && ff_only )); then
    echo "--check and --ff-only are mutually exclusive" >&2
    usage
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "not inside a git worktree" >&2
    exit 2
fi

if ! git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1; then
    echo "missing remote '$UPSTREAM_REMOTE'; add it with:" >&2
    echo "  git remote add $UPSTREAM_REMOTE $UPSTREAM_URL" >&2
    exit 2
fi

echo "== fetch $UPSTREAM_REMOTE (prune and tags) =="
if ! git fetch --prune --tags "$UPSTREAM_REMOTE"; then
    echo "fetch failed; no branch was changed" >&2
    exit 2
fi

if [[ ${#branches[@]} -eq 0 ]]; then
    branches=(master beta)
fi

result=0
current=$(git symbolic-ref --quiet --short HEAD || true)

for branch in "${branches[@]}"; do
    remote_ref="refs/remotes/$UPSTREAM_REMOTE/$branch"
    local_ref="refs/heads/$branch"

    if ! git rev-parse --verify --quiet "$remote_ref" >/dev/null; then
        echo "$branch: no $UPSTREAM_REMOTE/$branch; skipped"
        continue
    fi

    if ! git rev-parse --verify --quiet "$local_ref" >/dev/null; then
        if (( ff_only )); then
            if git branch --track "$branch" "$UPSTREAM_REMOTE/$branch"; then
                echo "$branch: created tracking $UPSTREAM_REMOTE/$branch"
            else
                echo "$branch: could not create the tracking branch" >&2
                result=1
            fi
        else
            echo "$branch: not created locally; run with --ff-only to create it"
            (( check_only )) && result=1
        fi
        continue
    fi

    ahead=$(git rev-list --count "$remote_ref..$local_ref")
    behind=$(git rev-list --count "$local_ref..$remote_ref")

    if (( ahead > 0 )); then
        echo "$branch: $ahead local commit(s) ahead of" >&2
        echo "  $UPSTREAM_REMOTE/$branch" >&2
        echo "  a mirror branch must stay upstream-only; move fork work" >&2
        echo "  to a fork/* branch" >&2
        result=1
        continue
    fi

    if (( behind == 0 )); then
        echo "$branch: up to date with $UPSTREAM_REMOTE/$branch"
        continue
    fi

    echo "$branch: behind $UPSTREAM_REMOTE/$branch by $behind commit(s)"
    if (( check_only )); then
        result=1
        continue
    fi

    if (( ! ff_only )); then
        echo "  run: $0 --ff-only $branch"
        continue
    fi

    if [[ "$current" == "$branch" ]]; then
        if ! git diff --quiet || ! git diff --cached --quiet; then
            echo "$branch: checked out with tracked changes;" >&2
            echo "  commit or stash first" >&2
            result=1
            continue
        fi
        if git merge --ff-only "$remote_ref"; then
            echo "$branch: fast-forwarded"
        else
            echo "$branch: fast-forward refused" >&2
            result=1
        fi
    else
        if branch_checked_out_elsewhere "$branch"; then
            echo "$branch: checked out in another worktree; refusing" >&2
            result=1
            continue
        fi
        if git update-ref -m "fork sync: fast-forward $branch" \
            "$local_ref" "$remote_ref" "$local_ref"; then
            echo "$branch: fast-forwarded"
        else
            echo "$branch: fast-forward failed" >&2
            echo "  (did the mirror branch move during the run?)" >&2
            result=1
        fi
    fi
done

exit "$result"
