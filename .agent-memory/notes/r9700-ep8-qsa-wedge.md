---
title: R9700 EP8 32k wedged rank 2 in gathered QSA WMMA
date: 2026-12-05
tags: [serve,gfx1201,ep8,wedge]
---

The 32k EP8 RCCL control reached the first forward and wedged GPU 2.
`rocm-smi` reported GPU 2 at 100% with no hipfire process. The last
logged kernel was `indexed_attention_gathered_wmma_f16_pm_gfx1201`.

After a clean boot, the same 32k EP8 run with
`HIPFIRE_QWEN4_QSA_WMMA_GATHER=0` loaded all eight ranks and produced
8 tokens: `ttft=8828.7 ms`, `decode=1.80 tok/s`. The guard reported all
eight GPUs idle afterwards. The gathered QSA WMMA path is the wedge. The
fallback route reaches a first token, but it is not a throughput path;
do not promote it as the default.

The 256k EP8 load reached rank 7 with +10.42 GiB headroom but timed out
before a first token; capacity is not the blocker. The 256k run has not
been repeated with the gate disabled.

The host was rebooted. `NoNewPrivs=0`, `sudo -n true` succeeds, and
`scripts/serve/r9700-wedge-guard.sh --check` reports all eight GPUs idle.
No throughput target is measured yet.

Qwen3.8-Flash-Next is staged at
`/data/ai/text/qwen3.8-flash-next-hfq-q8ple` (116.7 GiB, MQ4 XTS base +
Q8 PLE). Full evidence and the pending experiment matrix:
`docs/plans/2026-12-05-r9700-8x-flash-next-256k-throughput.md`.
DeepSeek V4.1 is not staged and has no run.
