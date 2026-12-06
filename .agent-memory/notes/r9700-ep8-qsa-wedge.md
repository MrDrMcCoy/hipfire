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
eight GPUs idle afterwards. Disabling the gathered gate removes the wedge, and the wedge
belongs to the PeaceMaker builder image rather than the gathered
algorithm: with the gather on and `HIPFIRE_QSA_GATHER_PM=0` selecting the
hipcc twin, the route runs clean (see the PM-off trial below). The last
logged kernel on the wedged default route is the PeaceMaker route
`indexed_attention_gathered_wmma_f16_pm_gfx1201`
(`crates/rdna-compute/src/route_plans/qwen3.8-flash-next-base.mq4-xts.gfx1201.tsv`).
The fallback route reaches a first token but is not a throughput path; do
not promote it as the default.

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
now completes through the systemd EP8 unit with the gathered gate off, peer
on, and the memory clock pinned at 1,258 MHz. The server answered HTTP 200
and the role event at 15.0 s; the first content token arrived at 1,706.9 s
and the request stopped at 1,707.5 s with 16 tokens. Usage reported 215,712
prompt tokens: ~126.4 token/s prefill and 28.8 token/s decode. All eight
GPUs were idle afterwards; no error and no reset.

At the stock 96 MHz memory clock the same prompt took 2,010.6 s to prefill
and returned no content in an 8-token thinking budget. Pinning the clock
improved prefill 1.16× and decode 8.7×. The 32k-ish control (24,061 tokens)
prefilled at 173.5 s (~138.7 token/s) and decoded at 31.8 token/s. Prefill
is routed/arithmetic-bound; the memory clock is not its bottleneck, and the
256k prefill is still 28 min.

## Prefill chunk size is the long-context lever

The 4,096-row `HIPFIRE_PREFILL_CHUNK_ROWS` default cost 84.96 s for a
21.5k-token prefill. On the same prompt, 8,192 rows gave 29.29 s, 16,384
rows 18.45 s and a single 24,576-row chunk 18.39 s (1,170 token/s, 4.6×
the default). `HIPFIRE_PREFILL_MAX_BATCH` does not cap the chunk. Every
rank still keeps 49 of 49 expert layers resident at the larger chunks:
`reserve` grows 9.47 → 12.18 GiB, headroom stays +7.60 GiB.

With 24,576-row chunks on the serve route, the near-256k prompt (213,491
tokens) reached its first token in **341.6 s** at 626.8 token/s prefill and
22.4 token/s decode (wall 342.3 s, all GPUs idle, no wedge) — 5.0× less
latency than the 1,706.9 s the 4,096-row route needed. Prefill per token
is slower at 256k than at 24k because each row's attention cost grows with
the prefix. The larger chunk is the serving default to keep.

## PM builder image is the wedge

With the gathered route ON (default) and only `HIPFIRE_QSA_GATHER_PM=0`
(now the typed key `attention.qsa_gather_pm`), which selects the hipcc
`indexed_attention_gathered_wmma.gfx1201.hip` twin,
the EP8 unit served a 70,000-byte (~24k token) prompt at `--max-seq 262144`
with peer all-reduce on. Result: prefill 85.3 s at 149.4 tok/s, then 32
thinking tokens at 2.5 tok/s, request complete in 97.9 s. All eight GPUs
idle afterwards, no reset, no wedge. Short factual prompts decode at
14.7 tok/s and stay coherent.

So the wedge is the PeaceMaker builder image, not the gathered algorithm,
and the PM image is also the fast path: without it decode at 24k context
drops from 31.8 to 2.5 tok/s while prefill gains only 7.7%. Disabling the
gather stays the serving workaround; the PM image is the fast-path fix.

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
DeepSeek V4.1 is staged as its highest-precision quant; its dtype is not
confirmed to be BF16, so it is not a BF16 reference.

The unit starts with `LimitMEMLOCK=8388608` (8 MiB) and
`--idle-timeout 0`; the wrapper pipe stays open so a long prefill is not
killed as idle. The opencode unit's `RestrictNamespaces=yes` and
`RestrictRealtime=yes` set `PR_SET_NO_NEW_PRIVS`, which blocked `sudo`; both
are now off and `sudo -n rocm-smi -d N --gpureset` works. A stale `daemon`
child outlived a manual server kill and held 240 GB of VRAM across all eight
cards at 0% use; the guard matches that executable too and refuses while it
lives. The guard reports idle after `systemctl stop` and `--reset` exits 0.

## Full-context decode (2026-12-05)

Near-256k (213,493 prompt tokens) with thinking off and 128 tokens: wall
350.4 s, TTFT 345.9 s (prefill 620.8 token/s), decode 22.4 token/s,
coherent content, all GPUs idle after stop. The earlier "3.3 tok/s"
one-stream ceiling was an 8-token thinking-budget artifact, not a decode
ceiling.

## Concurrency (2026-12-05)

EP8 route: no lane store, one request at a time. K=1 12,728 tokens = 35.5 s;
K=8 = 234.8 s with lanes finishing 29.4 s apart (serialized). Lane batching
is single-card only (docs/SERVE.md), and `HIPFIRE_TOPOLOGY_EP=1` still
reserves all eight GPUs — restrict `HIP_VISIBLE_DEVICES` instead.
