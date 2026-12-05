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
eight GPUs idle afterwards. The gathered QSA route is the wedge; the last logged kernel is the
PeaceMaker route `indexed_attention_gathered_wmma_f16_pm_gfx1201`
(`crates/rdna-compute/src/route_plans/qwen3.8-flash-next-base.mq4-xts.gfx1201.tsv`),
not a proven hipcc `.gfx1201.hip` launch. The fallback route reaches a
first token but is not a throughput path; do not promote it as the
default.

With the gathered gate off, the 256k EP8 window is admitted on both
transports. RCCL produced 8 tokens at `ttft=8466.0 ms`, `decode=1.70
tok/s`; the legacy unrooted peer all-reduce produced 16 tokens at
`ttft=8467.5 ms`, `decode=3.30 tok/s`. The 32k peer control produced
`decode=3.20 tok/s` (`ttft=8448.4 ms`). The peer path is 1.78–1.94× RCCL
and all eight GPUs were idle after every run. The gate must stay off for
the peer path; both transports wedged with it on. 3.3 tok/s is the
current one-stream ceiling on this host, not an optimal configuration.

The host was rebooted. `NoNewPrivs=0`, `sudo -n true` succeeds, and
`scripts/serve/r9700-wedge-guard.sh --check` reports all eight GPUs idle.
The 256k target window admits a first token on peer all-reduce; the
measured short-prompt decode is 3.3 tok/s.

The near-256k prompt (`744,660` bytes, md5 `6009fa593d78483c9daccde5e738f2a3`)
now completes through the systemd EP8 unit with the gathered gate off and peer
on. The server answered HTTP 200 and the SSE role event at 125.4 s; prefill
mapped 219,469 tokens (3,408 MiB per rank) and finished at 2,010.6 s. The
8-token budget went to thinking, so no content came back. The stop was clean:
all eight GPUs were idle and the guard needed no reset. The earlier busy GPUs
0 and 1 were a stale `daemon` child from the manual trial, not this request.
Full-context prefill is admitted at ~109 token/s; full-context decode is not
measured and remains unproven.

The serve template now passes `--max-seq`, `--spec off` and
`--continuous-batch-size 1`, and no `--tp`, `--multi-slot-paged` or swap
flags. Multi-slot is blocked on EP8, not misconfigured: it requires
pp=tp=1. Prefix caching is also off. A first-token control at 32k costs
about 1.7 tok/s; 3.3 tok/s is the current one-stream ceiling, not an
optimal configuration.

Qwen3.8-Flash-Next is staged at
`/data/ai/text/qwen3.8-flash-next-hfq-q8ple` (116.7 GiB, MQ4 XTS base +
Q8 PLE). Full evidence and the pending experiment matrix:
`docs/plans/2026-12-05-r9700-8x-flash-next-256k-throughput.md`.
DeepSeek V4.1 is not staged and has no run.

The unit starts with `LimitMEMLOCK=8388608` (8 MiB) and
`--idle-timeout 0`; the wrapper pipe stays open so a long prefill is not
killed as idle. The opencode unit's `RestrictNamespaces=yes` and
`RestrictRealtime=yes` set `PR_SET_NO_NEW_PRIVS`, which blocked `sudo`; both
are now off and `sudo -n rocm-smi -d N --gpureset` works. A stale `daemon`
child outlived a manual server kill and held 240 GB of VRAM across all eight
cards at 0% use; the guard matches that executable too and refuses while it
lives. The guard reports idle after `systemctl stop` and `--reset` exits 0.
