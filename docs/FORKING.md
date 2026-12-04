# Fork workflow

This fork tracks [warpfront/hipfire](https://github.com/warpfront/hipfire)
and carries its own changes on top. The goal is a fast daily driver on the
local eight-R9700 box without turning the fork into a permanent hard fork:
every fork change starts as an upstreamable patch. Read
[CONTRIBUTING.md](../CONTRIBUTING.md) for the upstream rules that still
apply, and [INDEX.md](INDEX.md) for the upstream documentation map.

## Remotes

| Remote | URL | Purpose |
|---|---|---|
| `origin` | `git@github.com:MrDrMcCoy/hipfire.git` | The fork. Branches and releases are pushed here. |
| `upstream` | `https://github.com/warpfront/hipfire.git` | Read-only source of changes. Pushing is disabled. |
| `codeberg` | Not configured yet | Optional quota-limited mirror. See below. |

Set up a fresh clone with:

```sh
git remote add upstream https://github.com/warpfront/hipfire.git
git remote set-url --push upstream DISABLED
git fetch upstream --prune --tags
```

## Branches

| Branch | Contents | May be pushed | How it moves |
|---|---|---|---|
| `master` | Upstream `master`, byte-identical | Yes, as a mirror | Fast-forward only |
| `beta` | Upstream `beta`, byte-identical | Yes, as a mirror | Fast-forward only |
| `fork/integration` | `beta` plus the fork commits | Yes | Merge or rebase `beta` in |
| `fork/<topic>` | One upstreamable change, cut from `beta` | Yes, as a PR branch | Rebase onto `beta` |

`master` and `beta` are **mirrors, not work branches**. Never commit to
them. If either has a local commit, the sync script stops and names the
problem. That rule is what keeps a release pull free of merge conflicts.

`fork/integration` is the branch that builds and serves on the box. It
merges `beta` (or `master` for a stable week) and the `fork/*` topics
that are not upstream yet. Keep it linear when possible so a bad merge is
easy to drop.

`fork/<topic>` branches follow the upstream naming intent, with `fork/` in
front to avoid colliding with upstream branches. One logical change per
branch. Cut from `beta` unless the change must also ship on the stable
line.

## Sync

```sh
# Report what is behind. Exit 1 when a mirror is stale.
scripts/fork/sync-upstream.sh --check

# Fast-forward both mirrors. Refuses a mirror with local commits.
scripts/fork/sync-upstream.sh --ff-only
```

Run the check before starting work and on a schedule. Upstream `beta`
moves several times a day, so a branch older than a day is already stale.
After the sync, rebase the active topic branch onto `beta`:

```sh
git fetch upstream --prune
git rebase upstream/beta
```

Do not merge `upstream/beta` into a topic branch. A merge hides the
conflict from the eventual upstream PR and makes the branch history
unreviewable.

## Making a change

1. Cut `fork/<topic>` from `beta`.
2. Write the test first when the change fixes a bug. Observe it fail.
3. Keep the change on the surface upstream owns. Do not mix a kernel
   change with a serving change and a doc rewrite in one branch.
4. Format only the files you changed:
   `scripts/fmt-changed.sh beta`.
5. Run the fork gate against the branch you cut from:
   `scripts/pre-commit-ci.sh upstream/beta`.
6. Run the relevant tests. GPU work needs the evidence the upstream PR
   template asks for, including the binary and prompt hashes for a perf
   claim.
7. Commit with an `Agent:` trailer naming the model and agent, for
   example `Agent: deepseek-v4.1-flash/OpenCode`. Upstream attribution
   checks reject a commit without one.
8. Open the upstream PR against `beta`. If the change is not acceptable
   upstream, keep it on `fork/integration` and record why in the commit
   body.

## Codeberg mirror

Codeberg enforces a **1 GiB repository limit** and rejects pushes once a
repository is over it. The fork's GitHub object database is about 1.3 GiB
because it mirrors every upstream work branch. That set can not be copied.
`master` and its merged release tags bundle to 275 MiB, measured
2026-12-04, which fits with room for growth.

The mirror is therefore **release-only**:

```sh
# Measure master and its merged tags. No push.
scripts/fork/mirror-codeberg.sh codeberg master

# Push only after the bundle passes.
scripts/fork/mirror-codeberg.sh --push codeberg master
```

The script refuses a remote whose URL is not Codeberg and stops at 90% of
the quota. It never mirrors `beta`, `fork/*`, or the upstream work
branches. If a future release line no longer fits, stop and reconsider
the mirror instead of deleting history.

## Attribution and licensing

The upstream licenses still apply. Keep `LICENSE`, `LICENSE-MIT`,
`LICENSE-APACHE`, `NOTICE`, `CREDITS.md`, and `PRIOR-ART.md` intact.
Mark modified files as modified when redistributing, and keep the SPDX
headers and copyright lines. Do not strip attribution to make a patch
smaller.

Fork-only files carry the same SPDX header as the file they extend. A new
shell script starts with the SPDX line and the hipfire notice used by the
other scripts.

## Fork-only paths

Keep fork files in these paths so an upstream sync never conflicts:

| Path | Contents |
|---|---|
| `docs/FORKING.md` | This document |
| `docs/plans/*fork*` | Fork planning records |
| `scripts/fork/` | Fork sync and mirror tooling |

Do not edit upstream-owned docs only to describe the fork. Put the fork
description here and link upstream docs instead.

## Upstream backpressure

A fork change that only works on this box is a local patch, not a feature.
Prefer, in order:

1. An upstream fix or feature that the fork can drop.
2. A small upstreamable patch with tests and evidence.
3. A documented local patch with a reason and an upstream issue link.

The fork carries no change that upstream already merged. Rebase before
adding a workaround, and delete the workaround when the upstream fix
arrives. The roadmap and the current local patches are in
[docs/plans/2026-12-04-fork-improvements.md](plans/2026-12-04-fork-improvements.md).
