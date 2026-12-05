---
title: R9700 EP8 32k wedged rank 2 in gathered QSA WMMA
date: 2026-12-05
tags: [serve,gfx1201,ep8,wedge]
---

The 32k EP8 RCCL control reached the first forward and wedged GPU 2.
`rocm-smi` still reports GPU 2 at 100% with no hipfire process. The last
logged kernel is `indexed_attention_gathered_wmma_f16_pm_gfx1201`, so the
next trial sets `HIPFIRE_QWEN4_QSA_WMMA_GATHER=0` and keeps the KV backend
unchanged. The 256k EP8 load reached rank 7 with +10.42 GiB headroom but
timed out before a first token; capacity is not the blocker.

Host recovery is blocked: `sudo` fails with
`The "no new privileges" flag is set`, `/sys/bus/pci/devices/*/reset` is
root-only, `rocm-smi -d 2 --gpureset` invokes sudo, and
`systemctl reboot --no-ask-password --no-block` returns
`Interactive authentication required`. A root-capable actor must reboot,
run `scripts/serve/r9700-wedge-guard.sh --check`, then start the EP8 32k
trial. No throughput number is measured.

Qwen3.8-Flash-Next is staged at
`/data/ai/text/qwen3.8-flash-next-hfq-q8ple` (116.7 GiB, MQ4 XTS base +
Q8 PLE). Full evidence and the pending experiment matrix:
`docs/plans/2026-12-05-r9700-8x-flash-next-256k-throughput.md`.
DeepSeek V4.1 is not staged and has no run.
