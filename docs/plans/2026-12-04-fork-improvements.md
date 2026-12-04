# Fork improvements after the upstream mirror

**State:** planned. Nothing in this record is shipped or measured on the
fork yet, except the 2026-12-04 bundle size below.

## Context

The fork was created on 2026-12-04 and is a full mirror of
`warpfront/hipfire` at `master` `c1061ff0` (v0.4.8, 2026-11-25). Local
`beta` tracked `upstream/beta` at `1464c2f7` (2026-12-04), 1,630 commits
ahead of `master`. The mirror carries 1,105 upstream branches and a
1.36 GB GitHub object database.

The local box has eight visible Radeon AI PRO R9700 cards (Navi 48,
`gfx1201`, 32 GB each), 251 GiB of RAM, and 32 CPU threads, on Debian
with ROCm under `/opt/rocm`. That hardware is the reason for the fork:
the upstream project qualifies Flash-Next expert parallelism on two and
four R9700s, not on eight.

The upstream rules still apply. Read [../FORKING.md](../FORKING.md) for
the branch model and the sync commands, and
[../../CONTRIBUTING.md](../../CONTRIBUTING.md) for the PR evidence rules.

## Measured baseline

| Fact | Value | Source |
|---|---|---|
| `master` bundle with merged tags | 275 MiB | `git bundle create` on 2026-12-04 |
| Codeberg quota | 1 GiB (rejected above it) | Host limit |
| Flash-Next EP admitted degree | `1..=8` on one exact arch | [multi-gpu.md](../multi-gpu.md) |
| Balanced expert ownership | `2..=4` only; static split at `5..=8` | Same |
| EP exactness evidence | EP2 and EP4 only | Same |
| EP2 at 32K | 30 of 49 routed layers resident, +0.34 GiB | Same |
| EP4 at 32K | 49 of 49 routed layers resident, +3.77 GiB | Same |
| EP8 at 32K | No measurement | Same |
| `hipfire fit` multi-GPU capacity | `UNDETERMINED`, sized at load | [CLI.md](../CLI.md) |
| Serve per-request progress | None; `/metrics` is completion-only | [SERVE.md](../SERVE.md) |

## Goals

1. Keep `master` and `beta` pure upstream mirrors so a release pull is a
   fast-forward.
2. Get a defensible answer for Flash-Next EP8 on eight R9700s before
   changing kernels.
3. Keep every fork change either upstreamable or explicitly local, with
   evidence.
4. Keep the Codeberg mirror under 1 GiB without deleting history.

## Non-goals

- Mirroring the 1,105 upstream work branches to Codeberg.
- `gfx1100`, `gfx1151`, or `gfx1153` work. This box has none of them.
- Python in the inference hot path, or a vendored kernel tree.
- Rewriting upstream docs to describe the fork. Fork prose stays in
  `docs/FORKING.md` and this directory.
- Changing an upstream default before an admission exists.

## Track A: fork substrate

**State:** implemented on `fork/infra` on 2026-12-04.

- `upstream` remote added; its push URL is `DISABLED`.
- Local `beta` tracks `upstream/beta`.
- `scripts/fork/sync-upstream.sh` fetches, reports behind/ahead, and
  fast-forwards a mirror only when it has no local commits.
- `scripts/fork/mirror-codeberg.sh` bundles `master` plus merged tags,
  refuses a non-Codeberg remote, and stops at 90% of the 1 GiB quota.
- `docs/FORKING.md` records the branch model and the attribution rules.

**Acceptance:** `sync-upstream.sh --check` exits 0 on a synced mirror and
1 on a stale one; `mirror-codeberg.sh` reports 275 MiB and no larger.

## Track B: `hipfire fit` answers EP capacity

**Priority:** first code change. **Effort:** about 2 to 4 days.

`hipfire fit` opens no GPU and reuses the loader's admission and
`expert_residency` code, but a multi-GPU load is reported as
`UNDETERMINED`. The docs already promise `topology: ep<N>` in the plan,
so the missing part is the per-rank answer: how many routed layers stay in
VRAM on the weakest rank, how many bytes are host-mapped, and which EP
levers are refused.

Work:

1. Read `topology.ep` (or an `--ep N` one-shot override only if upstream
   accepts a new flag) and the selected devices from the same config the
   load uses.
2. Project per-rank free VRAM from sysfs, the same way the single-GPU
   path does. Report every rank, not an average.
3. Reuse `Qwen4EpPlacement::local_count` for the `512 / N` expert split
   and `expert_residency` for the per-layer decision.
4. Report a refusal when the configured N is outside `1..=8`, when the
   devices are not one exact gfx1201 set, when a directed peer pair is
   missing, or when balanced ownership is unavailable at `N > 4`.
5. Keep the report honest: fit may still say `decided at load` for terms
   only the live device can size, but it must not say `UNDETERMINED` for
   the whole EP plan.

**Acceptance:** `hipfire fit qwen3.8:flash-next` prints one line per rank
on the eight-card box, never opens HIP, and the JSON has the same field
shape for EP1, EP2, EP4, and EP8. Upstream tests cover the parser and the
refusal; a CPU-only test covers the arithmetic.

**Upstream:** this is a small, useful patch. Open it against `beta` with
the single-GPU output as the regression.

## Track C: EP8 first light on eight R9700s

**Priority:** after Track B. **Effort:** about 3 to 5 days, measurement
only.

`topology.ep = 8` is admitted at the front door, but the docs record no
EP8 load, no EP8 exactness, and no EP8 speed. The first step is a load
and a battery, not a kernel change.

Work:

1. Check peer access for every directed pair before the load. EP refuses
   a missing pair and has no host-staged fallback.
2. Load `qwen3.8:flash-next` at EP8, 32K context, explicit `--kv-mode
   q8` and `--kv-backend vmm`. Record the per-rank fit line and the
   host-mapped bytes.
3. Run the greedy serve battery and the AR parity check against one card
   at 512, 8192, and 32768 context. Run native MTP where the checkpoint
   has a head.
4. Benchmark EP1, EP2, EP4, and EP8 with one binary and one model file:
   prefill at 4K and 8K, decode TG128 at 2K and 32K, three warm runs,
   medians.
5. Record the binary md5, model sha256, prompt md5, ROCm version, and
   the exact load line. A number without them is not evidence.

**Acceptance:** EP8 loads and serves the battery, or the first refusal is
named with the rank and the failing term. EP1, EP2, and EP4 numbers are
re-measured on the same boot, and EP2/EP4 exactness is unchanged.

**Stop rule:** if EP8 does not load, do not start kernel work. Fix the
admission or the topology first, and record the blocker.

## Track D: serve progress for long prefills

**Priority:** parallel with Track C, no GPU needed. **Effort:** about 3 to
5 days.

Upstream issue #1265 asks for per-request prefill/decode counters and
streamed tool-call argument deltas. The CLI already draws a prefill line
(`crates/hipfire-cli/src/prefill_progress.rs`), but the daemon reports
only `done` events in `/metrics`. A monitor therefore sees no progress
for the first 15 seconds and sees zero while a tool call is written.

Work:

1. Add a llama.cpp-shaped `GET /slots` endpoint, or a documented
   per-request event, with `n_prompt_tokens`, `n_prompt_tokens_processed`,
   and `n_decoded`. Keep `/metrics` unchanged.
2. Emit prefill progress from the start of the request, not after the
   first 15 seconds.
3. Stream tool-call argument deltas in the OpenAI `tool_calls` shape when
   the client asks for streaming.
4. Test the endpoint with a fake engine and a real 8K prompt. The real
   test is the existing serve harness.

**Acceptance:** a monitor sees prompt progress before the 15-second mark
and sees tool-call deltas while the call is generated. The `/metrics`
contract is unchanged, and an idle engine reports no progress.

**Upstream:** highly likely to land; this is the first preferred outcome
for the fork. Rebase onto `beta` and open the PR with the issue link.

## Track E: EP8 tuning, only after C

**Priority:** conditional. **Effort:** 1 to 3 weeks.

Do not start until Track C has numbers. Then pick one:

1. Extend balanced ownership certification from `2..=4` to `5..=8`. The
   certified owner-assign kernel covers 2..=4 today; at 5..=8 every rank
   logs `balanced ownership not admitted` and runs the static `e % N`
   split. At EP8 the static split is 64 experts per rank, which may be
   fine, so measure before writing a kernel.
2. If static EP8 loses to EP4, tune the resident-layer count, the
   long-prefill staging, and the owner-routed prefill instead. The EP4
   window has 49 of 49 layers resident; EP8 has no published figure.
3. Long context is the second question: whether EP8 serves 128K or 262K
   on eight 32 GB cards, and at what prefill cost.

**Acceptance:** a speed gate and an exactness gate on the same binary,
plus no regression at EP2 and EP4. A tuning change without both gates is
not a result.

## Track F: EP8 versus two EP4 replicas

**Priority:** after Track C. **Effort:** about 2 to 3 days, no code.

The box can serve one EP8 instance or two EP4 instances on four cards
each. Compare aggregate throughput for concurrent requests, not one
request. Two replicas duplicate the 70.9 GB split base and the 29.1 GB
PLE sidecar, about 200 GB of VRAM before KV, so the experiment must
prove it fits at the target context. Use one daemon per replica and a
round-robin proxy; do not add a supervisor to the engine until the
numbers justify it.

**Acceptance:** aggregate tok/s at 3 and 8 concurrent requests, with
per-request latency, and a memory report for both layouts.

## Track G: upstream loop

Every fork change starts as `fork/<topic>` from `beta` and opens upstream.
Track the PR in the branch body. If upstream declines, keep the change on
`fork/integration` only with a reason and an issue link. Rebase weekly
and delete a local workaround when the upstream fix lands.

## Order and effort

| Order | Track | Value | Effort | Blocks |
|---|---|---|---|---|
| 0 | A substrate | High | Done | Nothing |
| 1 | B fit EP capacity | High | 2-4 days | C, E |
| 2 | C EP8 first light | High | 3-5 days | E, F |
| 3 | D serve progress | Medium | 3-5 days | Nothing |
| 4 | E EP8 tuning | Medium | 1-3 weeks | Depends on C |
| 5 | F replicas | Medium | 2-3 days | Depends on C |
| 6 | G upstream loop | Continuous | Ongoing | Nothing |

## Risks

- **No eight-way peer access.** EP needs every directed card pair, and
  eight R9700s on one host may not be fully connected. Check this before
  the first load; the admission refuses and has no fallback.
- **VRAM at 32K is unknown.** EP4 keeps all 49 routed layers resident;
  EP8 keeps 64 experts per rank but no published residency figure. The
  first load may leave fewer layers resident or refuse.
- **Host RAM and GTT.** Host-mapped experts are charged per rank. A bad
  split can pin tens of GiB and fail the GTT gate. Measure before
  increasing context.
- **Upstream churn.** `beta` moves several times a day. A stale EP8
  branch is hard to compare against a moving baseline. Pin the upstream
  commit in the evidence.
- **Codeberg quota.** The guard stops at 90% of 1 GiB. If a release line
  outgrows it, stop the mirror rather than delete history.

## Open decisions

1. Is EP8 the primary serving layout, or two EP4 replicas for concurrency?
2. Should `fit` gain an `--ep N` flag, or only read `topology.ep`?
3. Is 32K the target context, or 128K/262K?
4. Does the fork push `fork/integration` to GitHub, or keep it local?

## Immediate actions

1. Create the `codeberg` remote and measure `master` with the guard.
2. Cut `fork/fit-ep-capacity` from `beta` and add the failing test.
3. Check peer access across all eight cards and record the topology.
4. Load EP8 at 32K and capture the per-rank fit lines.
5. Open the fit-capacity and serve-progress drafts upstream.
