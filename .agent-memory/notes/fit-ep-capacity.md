---
title: fit EP capacity: design, helpers and state
date: 2026-12-04
tags: fit, ep, qwen4, capacity, fork
---

Track B of the fork plan (`docs/plans/2026-12-04-fork-improvements.md`).
Code branch: `fork/fit-ep-capacity` from `beta`. Progress notes stay on
`fork/infra`.

## Why

`hipfire fit` answers `UNDETERMINED` for every multi-GPU load
(`crates/hipfire-cli/src/fit/mod.rs:818-835`). The loader already has the
pure, HIP-free pieces; fit must report one line per rank.

## Owner code paths (verified on the tree)

- `EffectiveTopology::Expert(ep)` from `normalize_mesh_shape(pp, tp, ep)`
  (`crates/hipfire-loader/src/admission.rs:195-199,3558`).
- `qwen4_ep_geometry_refusal(ep, pp, tp, arch, n_devices, emulated)`
  (`admission.rs:836`), `qwen4_ep_rank_devices(ep, physical, emulated)`
  (`admission.rs:879`), `qwen4_ep_device_refusal` (peer pairs; needs HIP at
  load, `admission.rs:911`).
- `Qwen4EpPlacement::local_count` / `max_local_count`
  (`crates/hipfire-arch-qwen4/src/weights.rs:2591-2613`); `with_expert_parallel`
  turns routed stacks into `ExpertSharded` (`weights.rs:1615`).
- `EpExpertSpans::stride(experts, ranks)` (`expert_residency.rs:3868`);
  `resident_split_ranks`, `routed_expert_bytes_ranks`,
  `host_mapped_bytes_ranks` (all take the rank-less manifest + spans and
  return the largest rank's budget, `expert_residency.rs:256-356,3711-3734`);
  `host_mapped_bytes_ranks` doc says the host gate charges the sum of ranks.
- `dedicated_slab_stage(stage, slab, expert_parallel)` refuses the slab stage
  under EP (`expert_residency.rs:2953`).
- Fit entry: `crates/hipfire-cli/src/fit/qwen4.rs` (`analyze`, `decide`,
  `host_findings`); wiring at `crates/hipfire-cli/src/fit/mod.rs:919-938`;
  `Qwen4Request` at `qwen4.rs:17`.

## Design

Per rank `r` of `ep` ranks: device `rank_devices[r]` (`FitDevice`), free
`devices[device].free`. Byte budget is uniform per the loader's rule (a layer
is resident on all ranks or none): `routed_expert_bytes_ranks` (largest
share) and `resident_split_ranks` (largest share) feed the same
`placement_layers` helper the single path uses; only the free VRAM differs per
rank. Host gate: sum of per-rank pinned bounds (`host_mapped_bytes_ranks` on
its own already returns per-rank). Peer access and the live reserve stay
"decided at load" (they need the live devices). Balanced ownership is
certified at 2..=4; at 5..=8 the static `e % N` split applies (note, not a
refusal).

## Steps

1. `[ ]` Refactor `qwen4.rs`: extract `placement_layers` + `census` from
   `decide`/`analyze_inventory` with no behavior change.
2. `[ ]` Add `analyze_expert_parallel` + unit tests (fake eight devices).
3. `[ ]` Wire `EffectiveTopology::Expert(ep)` in `mod.rs` (Pipeline keeps
   the old text), one note line per rank, keep the JSON shape.
4. `[ ]` `scripts/pre-commit-ci.sh origin/beta` + commit.
