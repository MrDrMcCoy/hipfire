# Interleaved AR / MTP A/B on the restored Flash-Next rung

Route: EP8, gather off, peer all-reduce on, chunk 24576, idle-timeout 0,
mclk 1,258 MHz. Prompt `benchmarks/prompts/bare_factual.txt` repeated to
86,000 bytes (md5 `e4e70189203848e36bd4ff2f7432f12d`), 19,316 prompt tokens,
greedy, thinking off, 64 content tokens.

Loads are fresh serve restarts in ABBA order `ar mtp mtp ar mtp ar ar mtp`. Run 1
of each load is a throwaway (the first request binds kernels and pages in); run 2
is the sample. Host load is sampled with every request, and `tau` is the gateway's
`hipfire_spec_tau` mean, read before the request.

## Second block (2026-12-11 01:16-01:39 UTC, after the reboot)

| slot | arm | run | host load | ttft s | decode tok/s | tau |
|---|---|---|---|---|---|---|
| 1 | ar | 1 | 2.09 1.62 0.89 | 37.968 | 32.70 | - |
| 1 | ar | 2 | 3.65 2.05 1.06 | 2.258 | 40.17 | - |
| 2 | mtp | 1 | 2.97 2.12 1.20 | 38.198 | 53.26 | - |
| 2 | mtp | 2 | 3.44 2.35 1.31 | 0.042 | 73.78 | 2.32 |
| 3 | mtp | 1 | 2.74 2.25 1.39 | 38.047 | 56.89 | - |
| 3 | mtp | 2 | 3.43 2.51 1.52 | 0.043 | 70.75 | 2.32 |
| 4 | ar | 1 | 13.07 12.36 5.77 | 37.521 | 38.86 | - |
| 4 | ar | 2 | 9.34 11.50 5.76 | 2.256 | 40.15 | - |
| 5 | mtp | 1 | 3.27 8.28 5.29 | 38.236 | 52.24 | - |
| 5 | mtp | 2 | 3.90 7.89 5.27 | 0.042 | 76.29 | 2.15 |
| 6 | ar | 1 | 2.59 5.93 4.87 | 37.493 | 38.95 | - |
| 6 | ar | 2 | 3.33 5.77 4.86 | 2.258 | 40.07 | - |
| 7 | ar | 1 | 8.88 10.56 7.04 | 37.721 | 38.91 | - |
| 7 | ar | 2 | 6.73 9.84 6.95 | 2.259 | 40.14 | - |
| 8 | mtp | 1 | 3.67 7.41 6.42 | 38.154 | 57.05 | - |
| 8 | mtp | 2 | 4.50 7.13 6.37 | 0.043 | 75.16 | 2.15 |

Per arm (run 2 only, one sample a fresh load):

- `ar` n=4: 40.07, 40.14, 40.15, 40.17 — median **40.15**, spread 0.25 %.
- `mtp` n=4: 70.75, 73.78, 75.16, 76.29 — median **74.47**, spread 7.3 %.
- ratio **1.855x**, bootstrap 95 % interval **[1.762, 1.900]** (4000 resamples of
  each arm's four loads, `fold.py`).

## Attribution of the decode number

Step cost, from the same samples:

- AR is one token a step: `1 / 40.15 = 24.91 ms`.
- MTP is `tau + 1 = 3.2` committed tokens a window (`20 windows` of 64 tokens in
  the request log) against `tau` 2.15-2.32: `2.235 / 74.47 = 30.01 ms`.
- So a verify window costs **1.20x** an AR step and commits **2.24 tokens**: the
  1.855x is `2.235 / 1.204`. Nothing in it comes from prefill (ttft is 0.04 s on a
  warm prefix) or from the client.

First-request effect, per arm:

- MTP run 1 runs at 52.2-57.1 tok/s, 20-31 % below its own run 2. The first
  request on a fresh load binds the draft head's verify kernels.
- AR run 1 runs at 32.7-38.95; the only low one is slot 1 at 32.70, i.e. the very
  first request of the block. Every later AR run 1 (slots 4, 6, 7) is 38.86-38.95,
  within 3 % of run 2.

Host load does not move decode here: slots 4 and 7 ran at load average 13.07 and
8.88 (the serve process's own rank walk plus `htop`/`nvtop`) and AR decode stayed
40.14-40.15. The load is recorded so a dirty load is visible, not to explain a
number.

tau drifts from 2.32 (slots 2, 3) to 2.15 (slots 5, 8) across the block, so the
depth in use is 2.15-2.32, not the configured 2.71 from the earlier single-card
run.

## First block (2026-12-11 00:55-01:10 UTC, before the reboot; 2 loads an arm)

| slot | arm | run 2 decode tok/s |
|---|---|---|
| 1 | ar | 39.86 |
| 2 | mtp | 74.00 |
| 3 | mtp | 73.74 |
| 4 | ar | 40.29 |

Ratio 1.84x, same shape as the second block. The two blocks agree, and the
pre-reboot block ran the same profile.
