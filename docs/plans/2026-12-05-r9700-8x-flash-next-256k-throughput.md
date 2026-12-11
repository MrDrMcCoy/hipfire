# 8× R9700 throughput for Qwen3.8-Flash-Next at 256k — 2026-12-05

**Lifecycle:** `planned`

**Scope:** host `/data/git/hipfire`, 8× gfx1201 (R9700), Qwen3.8-Flash-Next
MQ4 XTS + Q8 PLE, 262,144-token context, DeepSeek V4.1 engram/KV residency,
systemd user unit, GPU-wedge guards, mixed TP/EP and quantization selection.

**Status:** the EP8 route loads all eight ranks through the instance
wrapper. The 32k and 256k short-prompt controls produce first tokens; the
faster peer transport gives 3.2/3.3 tok/s. A near-256k prompt (219,469
tokens) stalls after prefill and wedges GPUs 0/1; `rocm-smi -d 0 --gpureset`
and `-d 1 --gpureset` recover them. Full-context throughput is not stable.
Multi-slot/hot-swap is unavailable on EP8 (`serve` requires pp=tp=1), and
`prefix_cache` is false. The host is idle now.

**Resume state (2026-12-05):** GPU reset works from this shell:
`NoNewPrivs:0`, `sudo -n true` succeeds, and `rocm-smi -d <N> --gpureset`
recovered the wedged GPUs. The serve template artifacts have been corrected
for `serve`'s 1 TiB swap ceiling and the EP8 single-slot route. The systemd
wrapper does not pass `--tp`; the `HIPFIRE_TOPOLOGY_EP=8` env is the load
path. Start at section 12. Do not run a full 256k prompt before the
single-slot requests in step 4.

## 1. Host facts

- CPU: AMD EPYC 7532, 32 cores / 64 threads.
- RAM: 251 GiB total; 61 GiB free and 34 GiB shared during the run.
- GPU: 8× AMD Radeon AI PRO R9700 (Navi 48), `gfx1201`, 32,624 MiB each.
- Peer access: every pair `True`; weight 40 GB/s; all pairs are two PCIe
  hops, not a single switch hop. Link type between every pair is `PCIE`.
- All eight GPUs sit on NUMA node 0.
- Kernel command line carries `iommu=off`, `amd_iommu=off`,
  `pcie_aspm=off`, `amdgpu.vm_update_mode=0`, `amdgpu.uni_mes=0`,
  `amdgpu.mes_log_enable=1`, `amdgpu.ras_enable=0`.
- `amdgpu.gpu_recovery=-1` (auto), `amdgpu.mes_watchdog_mode=0` (off),
  `amdgpu.queue_preemption_timeout_ms=9000`, and `amdgpu.lockup_timeout`
  is not named on the command line.
- `ulimit -l` is 8192 KiB in this shell, not unlimited.

`amdgpu.mes_log_enable=1` is already present. In the four-card
`r9700-stack` GLM runs it removed every `INVALIDATE_TLBS` MES timeout over
24 launches with no throughput change, yet this host still wedged with it
enabled, so it is not the cure. A disabled MES watchdog and an unnamed
`lockup_timeout` are relevant to recovery, not proven causes. The observed
GPU busy state survived process exit, so a guard must reset the GPU rather
than only kill the process.

## 2. Model facts

### Qwen3.8-Flash-Next

Source: `/data/ai/text/Qwen3.8-Flash-Next` (133 safetensors shards, 267 GiB).

- 48 layers, hidden 2,560, 512 routed experts, top-10 routed experts,
  640 MoE intermediate width.
- Max positions 262,144; the target 256k is the model maximum.
- Native artifact at
  `/data/ai/text/qwen3.8-flash-next-hfq-q8ple/qwen3.8-flash-next-base.mq4-xts`:
  70,888,270,360-byte base and 54,400,269,312-byte Q8 PLE sidecar,
  hard-linked as `qwen3.8-flash-next-base.mq4-xts.ple-q8`.
- Total resident file size is 125.3 GB decimal (116.7 GiB).
- Expert hotset is for gfx1201 but `expert-parallel placement` does not use
  it; this run used whole-layer placement.

The Qwen4 EP loader prints `reserve 9,587 MiB` at 256k, including
`QSA context 4,080 MiB`, `state 485 MiB`, `forward 1,507 MiB`,
`F16 weight shadows 1,238 MiB`, `INT8 shared-expert shadows 239 MiB`,
`QSA selector 80 MiB`, `QSA gather 512 MiB`, and the rest in small
slabs. Per-rank expert bytes are 7.63 GiB (49 MoE layers × 159.4 MiB).

| Context | Trunk | Experts | Reserve | Free | Headroom |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 4.37 GiB | 7.63 GiB | 5.46 GiB | 31.77 GiB | +14.32 GiB |
| 262,144 | 4.37 GiB | 7.63 GiB | 9.36 GiB | 31.77 GiB | +10.42 GiB |

Both contexts fit on every rank. Capacity is not the 256k blocker.

### DeepSeek V4.1-Flash

Source: `/data/ai/text/DeepSeek-V4.1-Flash-1017`.

- 40 layers, hidden 5,120, 384 routed experts, top-6 routed experts,
  2,304 MoE intermediate width; max positions 1,048,576.
- Engram tables: layers `[1, 14]`, 384,006,168 and 384,016,682 embeddings,
  8 heads × 256 dim, vocab 16,000,000, max n-gram size 4.
- Engram table file:
  `/data/ai/text/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`,
  110,595,290,816 B.
- Staged weights are GGUF, not hipfire HFQ. hipfire refuses GGUF weight
  input (0.5.0), and there is no engram implementation in
  `crates/` (`engram` matches zero source files). DeepSeek V4.1 is therefore
  not servable through hipfire yet, with or without offload.

A 256k DeepSeek request is within the model's 1M window. The engram table
alone is 110.6 GB, larger than one R9700, so engram rows must be host-backed
with a bounded hot cache. This is a missing feature, not a configuration
choice.

## 3. What the 8-GPU runs proved

### 3.1 32k EP8: one run wedged, a retry only reached rank 6

Commands:

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
  hipfire run … --max-seq 32768 --spec off -n 8
```

The first 32k run loaded all eight ranks on devices 0–7. Rank 7 printed
`loaded … max_seq 32768`, with +14.32 GiB headroom per rank. The first
forward did not reach sampling in 20 minutes. The process was terminated.
`rocm-smi` then reported GPU 1 and GPU 2 at 100% use, with no hipfire
process alive. A later check reported 100% on GPUs 1 and 2 and 0% on the
rest. The host was rebooted; all eight GPUs returned to 0%.

A second 32k run used the RCCL path
(`HIPFIRE_EP_PEER_ALLREDUCE=0`, confirmed installed at
`/opt/rocm/lib/librccl.so`) and a 2,700-second timeout. It loaded all
eight ranks and entered the first forward after about six minutes. All eight
GPUs were at 9–25% use, then only GPU 2 stayed at 100% and the rest fell to
3–4%. There was no output. After the process was killed, GPU 2 remained at
100% and the others at 3–4%, with no hipfire process alive.

The log has 327 lines and 49 `unplanned kernel` warnings after the route
plan was ready; the last is `indexed_attention_gathered_wmma_f16_pm_gfx1201`.
That is a rank-local kernel wedge, not a load failure and not a peer
all-reduce failure. It also does not prove which kernel wedged. The
`indexed_attention_gathered_wmma` gate is `HIPFIRE_QWEN4_QSA_WMMA_GATHER`,
and the next trial should disable that gate before changing the KV backend.
The peer path wedged GPUs 1 and 2; the RCCL path wedged GPU 2 only.

What is established: 32k reaches the first forward and can wedge one rank
on either peer path, and the host needs a reboot to clear the busy GPU.
What is not established: a first token at 32k, and whether the gathered
WMMA path is the wedge. The clean-boot gate-disabled trial in §3.4 answers
the second question.

### 3.2 256k EP8 on the default route: load reaches rank 7, then expires

Command:

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
  hipfire run … --max-seq 262144 --spec off -n 8
```

- Ranks 0–6 loaded. Rank 7 printed its reserve and
  `headroom +10.42 GiB`, but the run did not reach a first token before
  the 1,200-second timeout.
- The log ends after rank 7's reserve line. There is no rank 7 `loaded`
  line and no sampling line.
- The 32k retry reached only rank 6 in 15 minutes. Both timeouts were
  shorter than the measured cold load, so neither run is a first-token test.
- With the gathered gate off the 256k run reached a first token on both
  transports (§3.6 and §3.7). The 256k capacity case is admitted; the
  default route's timeout is a load-time question, not a capacity limit.

### 3.3 EP8 constraints from the code

`docs/CONFIG.md` and the run log show:

- EP8 is admitted, but `balanced ownership` is admitted only up to four
  ranks; eight ranks use a static split. Hot-expert imbalance is distributed
  statically, not balanced per step.
- EP rejects DFlash, DSpark, n-gram drafting, adaptive KV, EAGLE, an
  experts-per-token override, and non-single compute placement.
- EP does not use the expert hotset.
- `topology.ep` requires `pp = tp = 1`, and all ranks must be one exact arch
  with peer access between every pair. Mixed TP + EP is not admitted by the
  current carrier, so any TP2/TP4 proposal needs a carrier change first.
- Qwen4 EP ranks use `QSA context` (paged VMM KV), not the full-slab KV path.

### 3.4 32k EP8 with the gathered QSA WMMA gate disabled

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
HIPFIRE_QWEN4_QSA_WMMA_GATHER=0 \
HIPFIRE_EP_PEER_ALLREDUCE=0 HIPFIRE_EP_PEER_ALLREDUCE_DECODE=0 \
  hipfire run … --max-seq 32768 --spec off -n 8 --stats
```

The run loaded all eight ranks and produced 8 tokens with
`ttft=8828.7 ms` and `decode=1.80 tok/s` on prompt md5
`4800a2ddde4312e40d692bd4d6ac193f`. The guard reported all eight GPUs
idle afterwards. Disabling the gathered gate removes the wedge, but §3.9
shows the wedge belongs to the PeaceMaker builder image rather than the
gathered algorithm: the hipcc gathered twin runs clean. The last logged
kernel is the PeaceMaker route `indexed_attention_gathered_wmma_f16_pm_gfx1201`
(`crates/rdna-compute/src/route_plans/qwen3.8-flash-next-base.mq4-xts.gfx1201.tsv`).
The fallback route reaches a first token but is far too slow to
serve. The next step is a fast non-wedging path, not promoting the
fallback.

### 3.5 32k EP8 with the gathered gate off and peer all-reduce on

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
HIPFIRE_QWEN4_QSA_WMMA_GATHER=0 \
HIPFIRE_EP_PEER_ALLREDUCE=1 HIPFIRE_EP_PEER_ALLREDUCE_DECODE=1 \
  hipfire run … --max-seq 32768 --spec off -n 16 --stats
```

All eight ranks loaded and the run produced 16 tokens with
`ttft=8448.4 ms` and `decode=3.20 tok/s` on prompt md5
`4800a2ddde4312e40d692bd4d6ac193f`. The guard reported all eight GPUs
idle afterwards. With the gathered route disabled, the legacy unrooted
peer all-reduce runs without a wedge and is 1.78× the RCCL decode result
in §3.4. The gathered gate is required for the peer path: the default
route with both peer transports wedged, and the gate is the variable that
changed.

### 3.6 256k EP8 with the gathered gate off and RCCL

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
HIPFIRE_QWEN4_QSA_WMMA_GATHER=0 \
HIPFIRE_EP_PEER_ALLREDUCE=0 HIPFIRE_EP_PEER_ALLREDUCE_DECODE=0 \
  hipfire run … --max-seq 262144 --spec off -n 8 --stats
```

The run loaded all eight ranks and produced 8 tokens with
`ttft=8466.0 ms` and `decode=1.70 tok/s`. The guard reported all eight
GPUs idle afterwards. The target 256k window is admitted on the fallback
route. The decode figure is slightly below the 32k RCCL control; RCCL is
not the fast transport here.

### 3.7 256k EP8 with the gathered gate off and peer all-reduce on

```bash
HIPFIRE_TOPOLOGY_EP=8 HSA_USERPTR_FOR_PAGED_MEM=1 \
HIPFIRE_QWEN4_QSA_WMMA_GATHER=0 \
HIPFIRE_EP_PEER_ALLREDUCE=1 HIPFIRE_EP_PEER_ALLREDUCE_DECODE=1 \
  hipfire run … --max-seq 262144 --spec off -n 16 --stats
```

The run loaded all eight ranks and produced 16 tokens with
`ttft=8467.5 ms` and `decode=3.30 tok/s`, with all eight GPUs idle
afterwards. The target window and the faster peer transport coexist for
a short prompt. That is 1.94× the RCCL 256k result. It is still below a
serving target; the next lever is the gathered prefill route or the
host/peer topology, not the quantization format or the KV window.

The measured decode with the target window reserved is 3.3 tok/s on an
83-byte prompt. That is not a full-context decode rate; the KV working set
in these trials is small. The 256k capacity and the non-wedging route are
established; the fast route and the full-context rate are not.

### 3.8 Near-256k prompt on the EP8 serve route

A 744,660-byte prompt (md5 `6009fa593d78483c9daccde5e738f2a3`) was sent
through the EP8 serve route with the gathered gate off and peer on, from the
systemd unit, with the memory clock pinned at 1,258 MHz. The server answered
HTTP 200 and the role event at 15.0 s. The first content token arrived at
1,706.9 s (28.45 min) and the request stopped at 1,707.5 s: 16 content
tokens, `usage.prompt_tokens=215,712`. That is ~126.4 token/s prefill and
28.8 token/s decode. All eight GPUs were idle afterwards; no error and no
reset.

At the stock 96 MHz memory clock, the same prompt took 2,010.6 s to prefill
and returned no content in an 8-token thinking budget. Pinning the memory
clock improved prefill by 1.16× and decode by 8.7×. The 256k prefill is
still 28 min: the memory clock is not the prefill bottleneck. The 32k-ish
control (24,061 tokens, same pinned clock) prefilled at 173.5 s (~138.7
token/s) and decoded at 31.8 token/s, so prefill is routed/arithmetic-bound,
not bandwidth-bound.

### 3.9 Gathered route on with the PM builder image off

The gathered gate was on, as in the default route, and only the PeaceMaker
builder image was disabled with `HIPFIRE_QSA_GATHER_PM=0`. That selects the
hipcc `indexed_attention_gathered_wmma.gfx1201.hip` twin in
`qsa_gathered_wmma` (`crates/rdna-compute/src/tensor_ops.rs`); the flag is a
typed key now (`attention.qsa_gather_pm`, experimental). The trial ran
from the systemd unit at `--max-seq 262144`, peer all-reduce on, with a
70,000-byte prompt (about 24k tokens) and then two short prompts.

| route | prefill (24k) | decode (24k ctx) | decode (short ctx) | wedge |
|---|---|---|---|---|
| gathered off (fallback) | 138.7 tok/s | 31.8 tok/s | – | no |
| gathered on, PM off | 149.4 tok/s | 2.5 tok/s | 14.7 tok/s | no |
| gathered on, PM on (default) | – | – | – | GPU 2 |

The trial completed at 97.9 s: prefill 85.3 s at 149.4 tok/s, then 32
thinking tokens at 2.5 tok/s. A short factual prompt decoded at 14.7 tok/s
and produced coherent text ("The capital of France is Paris, and the
capital of Japan is Tokyo."). All eight GPUs were idle afterwards, and the
wedge guard reported no reset needed.

Two results:

- The PM builder image is the wedge, not the gathered kernel. The same
  gathered algorithm through the hipcc twin runs at 24k context and at
  short context with no hang and no reset.
- The PM route is also the fast route. Removing it costs 12.7× decode at
  24k context (2.5 vs 31.8 tok/s) and buys 7.7% prefill. Prefill is not
  attention-bound at 24k, so there is nothing to trade.

That closes the gate-versus-PM question: a usable gathered route needs the
PM builder image fixed, not the gather disabled. Disabling the gather stays
the serving workaround (peers on), and the PM image is the fast-path fix to
pursue.

## 4. Candidate serve configuration

This is the target, not a measured winner. It is one fixed slot: the
release's multi-slot route refuses an EP8 model (see §5).

```bash
export HIPFIRE_TOPOLOGY_EP=8
export HIPFIRE_EP_PEER_ALLREDUCE=1
export HIPFIRE_EP_PEER_ALLREDUCE_DECODE=1
export HIPFIRE_QWEN4_EP_EXPERT_HOTSET=0
export HIPFIRE_QWEN4_QSA_WMMA_GATHER=0
export HIPFIRE_PREFILL_CHUNK_ROWS=4096

exec hipfire serve \
  --model /data/ai/text/qwen3.8-flash-next-hfq-q8ple/qwen3.8-flash-next-base.mq4-xts \
  --max-seq 262144 \
  --spec off \
  --continuous-batch-size 1 \
  --idle-timeout 0
```

The instance wrapper passes the process-wide settings. A direct
`serve --tp 8` is rejected for qwen4: "this model family cannot be
split across GPUs with --tp 8". The `HIPFIRE_TOPOLOGY_EP=8` route loads
all eight rank shards (see §3.7). The wrapper, not the flag, is the
only EP8 entry point in this release.

The profile also exports two settings that `serve` does not accept as
flags:

- `HIPFIRE_PREFILL_CHUNK_ROWS=4096`: a 4,096-row ordinary prefill on exact
  gfx1201. The arch default is 4,096; the built-in generic value is 512.
- `HIPFIRE_OFFLOAD_EXEC=pcie`: host-mapped cold weights run on the GPU over
  the link. The alternative is `passback` for a measured CPU split.

The first is the main prefill lever. The second is unmeasured here.

Host, not hipfire: pin the memory clock at its 1,258 MHz maximum (the user's
`gpupower.service` does this at boot). At the stock 96 MHz memory clock,
short-prompt decode was 3.3 token/s; at 1,258 MHz it was 28.8–31.9 token/s.
Prefill moved only 1.16×, so this is a decode fix, not a 256k prefill fix.

Why these values:

- `HIPFIRE_QWEN4_QSA_WMMA_GATHER=0`: the 32k RCCL run's last logged
  kernel was `indexed_attention_gathered_wmma_f16_pm_gfx1201`. The hg4 route
  is slower per token in isolation, but it is the control that tells the
  wedge apart from a peer/collective fault. Do not change KV backend in the
  same trial.
- `--max-seq 262144` is the target window. The QSA mapping at 180,224
  tokens is 2,832 MiB per rank, so the window is admitted.
- `--spec off`: EP refuses MTP, DFlash, DSpark, and n-gram drafting.
- No multi-slot flag: `serve` requires pp=tp=1 for experimental
  multi-slot, so the 8×R9700 EP8 route cannot park sessions. One fixed
  slot is the only route in this release (see §5).
- `--continuous-batch-size 1`: one lane, because only one slot exists.
  A larger value is a later A/B after upstream multi-slot EP support.

`HIPFIRE_IDLE_TIMEOUT=0` disables the default 300 s idle eviction;
otherwise a model is unloaded between long-context turns.

`HIPFIRE_EP_PEER_ALLREDUCE=1` selects the legacy unrooted peer
all-reduce. RCCL is installed (`/opt/rocm/lib/librccl.so`) and remains
the fallback when peer access is unavailable. With the gathered gate off,
the peer path runs without a wedge and beats RCCL at both 32k (§3.5) and
256k (§3.7). With the gathered gate on, both transports wedged; do not
enable the peer path without the gate off until the gathered route is
fixed.

`HIPFIRE_QWEN4_EP_EXPERT_HOTSET=0` is explicit because EP ignores the
hotset. Leaving it unset is equivalent, but the explicit value prevents
a future loader change from applying a sidecar whose placement contract
differs.

## 5. Session residency and hot swap (blocked on EP8)

The release cannot hot-swap 256k KV contexts on this 8-GPU EP8 route.
`hipfire serve --multi-slot-paged` with `HIPFIRE_TOPOLOGY_EP=8` fails
closed:

> experimental multi-slot requires pp=tp=1; multi-slot serve has no backend
> without its slot engine, so it fails closed instead of serving lazily

The route also reports `multi_slot:false` and `prefix_cache:false`. There
is no page-level cold-KV tier and no parked-session path on EP8.

Measured QSA context mapping on this route: at 180,224 tokens, 2,832 MiB
target per rank; at 106,496, 1,704 MiB; at 219,469, the run stalled.
At 256k, extrapolate about 4 GiB per rank, about 32 GiB across eight
ranks. The host has 249 GiB total, so one slot fits; eight parked slots
would not.

The plan cannot make hot-swapping work by configuration. The options are:

1. Wait for upstream multi-slot support on the EP route, then re-run.
2. Serve one fixed slot per rank set, with no parked sessions.
3. Use single-device multi-slot for a small model, not Flash-Next.

The request for many concurrent hot-swapped 256k sessions is blocked by
the serve implementation; this plan does not satisfy it.

The near-256k request also logged `session cache: skipped <N>-token
snapshot (budget)` for every 100k+ snapshot. The S1 host snapshot path
does not keep a long-context snapshot under the current budget. Prefix
sharing is unavailable on this route (`prefix_cache:false`), so repeated
system prompts duplicate the prefix.

A cold-KV page tier (hot pages in VRAM, cold pages in host memory,
per-request swap) does not exist in the EP route. Treat it as a code
change, not a config toggle.

## 6. systemd user unit

Unit: `deploy/systemd/hipfire-serve@.service`

```ini
[Unit]
Description=hipfire serve instance %i
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
Environment=HOME=%h
EnvironmentFile=-%h/.config/hipfire/serve/%i.env
ExecStartPre=/data/git/hipfire/scripts/serve/r9700-wedge-guard.sh --check
ExecStart=/data/git/hipfire/scripts/serve/hipfire-serve-instance.sh %i
ExecStopPost=-/data/git/hipfire/scripts/serve/r9700-wedge-guard.sh --reset
Restart=no
TimeoutStopSec=45
KillMode=control-group
OOMScoreAdjust=-500
LimitMEMLOCK=8388608
LimitNOFILE=1048576
MemoryMax=90%
TasksMax=infinity

[Install]
WantedBy=default.target
```

`LimitMEMLOCK=8388608` is the 8 MiB hard limit this host reports
(`ulimit -Hl`); a start with `LimitMEMLOCK=infinity` fails because the
user manager cannot exceed its hard limit. To raise the limit, add
`DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf` and a
`w00t soft/hard memlock unlimited` line in `/etc/security/limits.d/` as
root, then log in again. Until then, the unit starts with the 8 MiB cap.

`Restart=no` is deliberate: a restart into a still-wedged GPU would loop,
and the guard cannot reset without root. A human resets the GPUs and starts
the unit again.

The instance reads a shell environment file:
`~/.config/hipfire/serve/qwen38-flash-next-ep8-256k.env`. The repo copy is
`configs/serve/qwen3.8-flash-next-ep8-256k.env`. Install it with:

```bash
install -d ~/.config/hipfire/serve
install -m 600 \
  configs/serve/qwen3.8-flash-next-ep8-256k.env \
  ~/.config/hipfire/serve/qwen38-flash-next-ep8-256k.env
install -d ~/.config/systemd/user
install -m 644 deploy/systemd/hipfire-serve@.service \
  ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now \
  hipfire-serve@qwen38-flash-next-ep8-256k
```

The repo profile sets `HIPFIRE_BIN` to the build in this checkout. An
installed user replaces it with `~/.hipfire/bin/hipfire` or the install
prefix from `scripts/install.sh`. There is no `~/.hipfire/bin/hipfire` on
this host yet.

Both scripts must be executable. The unit is verified with
`systemd-analyze verify deploy/systemd/hipfire-serve@.service` after
`chmod +x`; without the executable bit the unit fails with
`Permission denied` before it starts.

The guard runs before start and after stop. It is not a sandbox; it is a
GPU-state check, a warning surface, and a best-effort reset.

## 7. GPU-wedge guard

Script: `scripts/serve/r9700-wedge-guard.sh`

Modes:

- `--check`: fail if fewer than eight GPUs or if a GPU is busy with no
  hipfire process. Warn when a kernel parameter is unset or differs from
  the unmeasured hypothesis; the parameter check is not a gate.
- `--reset`: reset any busy GPU with no hipfire process. Use
  `sudo -n rocm-smi -d N --gpureset`; if that is unavailable, print the
  exact reboot command and return 75.
- `--dry-run`: print the plan without resetting.

The guard observes:

- GPU count and architecture;
- `rocm-smi --showuse` after a settle delay;
- `/proc/cmdline` for `amdgpu.lockup_timeout`, `mes_watchdog_mode`, and
  `gpu_recovery`, as warnings only;
- the absence of a live hipfire process before a reset.

It does not reset a GPU while a hipfire process is alive. It does not
continue when only some of the eight GPUs are present. It does not fail a
service start over an unmeasured kernel parameter or a low shell memlock
limit; those are warnings, because no evidence says the service is unsafe.

Validation on this host (2026-12-05):

- `--dry-run` and `--check` pass when all eight GPUs are idle; `--check`
  prints the three parameter warnings and exits 0.
- `--reset` with all idle exits 0 and resets nothing. The earlier
  `no new privileges` blocker is gone after the opencode unit fix and the
  host reboot; `sudo -n rocm-smi -d N --gpureset` now runs.
- `systemctl --user start hipfire-serve@qwen38-flash-next-ep8-256k`
  reports active under the 8 MiB memlock cap and `--idle-timeout 0`.
- A near-256k prompt then answered HTTP 200/role at 125.4 s, finished
  prefill at 2,010.6 s and stopped clean with all eight idle (see §3.8).
  The previous busy GPUs 0/1 were a stale `daemon` child, not a wedge.
  GPU use alone is not a liveness check; the guard's process check now
  sees that child.

### Kernel command line

Measured external finding: the four-card `r9700-stack` GLM runs report that
`amdgpu.mes_log_enable=1` removes every `amdgpu: MES failed to respond to
msg INVALIDATE_TLBS` timeout over 24 launches and leaves throughput equal
(56.0/56.2/55.6 tok/s decode; 213/215/214 tok/s prefill). This host
already carries `amdgpu.mes_log_enable=1`, so that flag is not the lever
for the EP8 first-forward wedge.

The same draft uses `amdgpu.gpu_recovery=0` deliberately under vfio
passthrough, because a GPU reset there takes the whole host offline. This
host is not passthrough; do not copy that value as a general
recommendation. A recovery value is a containment choice, not a measured
fix.

The current unmeasured hypothesis in this file was
`amdgpu.lockup_timeout=60000 amdgpu.mes_watchdog_mode=2
amdgpu.queue_preemption_timeout_ms=60000`. Do not apply it as a default.
A long timeout can turn a recoverable hang into a permanent busy GPU, and
no source measures a win on this EP8 path. Keep at most one variable at a
time as an experiment, after a clean boot, with the failure mode named in
advance.

What is left as a hypothesis: if MES watchdog detection fires during a
256k prefill or all-reduce, it can reset a rank and destroy the
collective. Enabling the watchdog is not the same as shortening its
timeout; this file has no measurement of either.

There is no measured kernel-line change to apply. Keep the current line.
The earlier helper `scripts/serve/set-r9700-kernel-cmdline.sh` wrote the
unmeasured values and was removed, because a boot-time experiment without
a control is not evidence.

### Memlock

The current shell reports `ulimit -l` 8,192 KiB hard; the unit starts with
`LimitMEMLOCK=8388608` (8 MiB). A request for `infinity` fails at start
because a user service cannot exceed its manager's hard limit. With root, set
in `/etc/systemd/user.conf`:

```ini
DefaultLimitMEMLOCK=infinity
```

Then run `systemctl --user daemon-reexec` and restart the unit. Without
this, the unit stays at the 8 MiB cap; it starts, but a larger pinned
allocation fails. The same 8 MiB limit is why a manual pinned run needs
`ulimit -l unlimited` from a login shell with a higher hard cap.

The guard's liveness check matches `hipfire serve`/`run` and any process
whose executable lives under a `hipfire` path. That includes the `daemon`
child, which outlived a manual server kill and held 240 GB of VRAM at 0%
use across all eight cards. GPU use alone is not a liveness check. Kill the
stale child before a start; the guard then reports an alive process instead
of an idle GPU.

## 8. DeepSeek V4.1 residency plan

DeepSeek is not servable today. The design target is:

- Place the 110.6 GB engram table in host memory with a small
  per-layer hot-row cache in VRAM. Engram layers 1 and 14 are sparse
  lookups, not dense GEMMs, so hot rows should be selected from request
  n-grams and a calibrated corpus.
- Keep hot routed experts resident; park cold experts in host memory and
  pass them back on demand. The existing `offload_passback` route is for
  dense weights and experts, not engram rows.
- Keep hot KV pages in VRAM and demote cold pages to host memory per
  session. The route has no multi-slot or page-level KV, so this is a
  code change first.
- The `engram` table must be host-mapped or read through a bounded cache;
  a BF16 engram table does not fit any R9700.
- A fresh DeepSeek artifact cannot be produced from its GGUF source by
  hipfire; the source must be safetensors and the carrier needs an engram
  implementation first.

This is a feature project, not a serve flag.

### What the source actually is (2026-12-05)

The host does not hold a BF16 DeepSeek. `/data/ai/text/DeepSeek-V4.1-Flash-1017`
is 517 GB of 48 safetensors shards whose own metadata says
`quantization_config: {fp8, weight_block_size [32, 32], scale_fmt ue8m0,
expert_dtype fp4}`. Read from the headers:

| Shard | Contents |
|---|---|
| 1 | 263 BF16 tensors (dense, attention, gates), 0.97 GB |
| 5–40 | 1,152 `I8` + 1,160 `F8_E8M0` scale tensors per layer: routed experts as E4M3 bytes with one E8M0 scale per 32×32 block, 7.4 GB |
| 48 | engram layer 14 table `F8_E4M3 [384,016,682, 256]` 91.6 GiB plus its `F8_E8M0 [384,016,682, 8]` scales 2.9 GiB, `wkv` `F8_E4M3 [25,600, 6,144]`, `q_weight`/`k_weight` BF16 |

The text config: 40 layers, 384 routed experts top-6 with 1 shared,
hidden 5120, MoE intermediate 2304, `q_lora_rank` 1280, `head_dim` 512,
`num_key_value_heads` 1, rope YaRN ×16 from 65,536, `max_position_embeddings`
1,048,576, engram layers 1 and 14 (8 heads, 256 dims, 384,006,168 and
384,016,682 rows, max n-gram 4), DSpark layers 37–39, block 5, Markov rank
256, index attention 512 on eight source layers, `compress_ratios` up to 2.

So:

- The expert and engram tables are **already low precision** (FP8 E4M3 with
  E8M0 block scales). A hipfire artifact is a re-quantization of FP8, not of
  BF16, and the only exact reference is the FP8 source itself. The quantizer
  already reads this shape (`dequant.rs::tensor_to_f32_with_optional_fp8_scale`
  handles `I8`/`F8_E4M3` + `F8_E8M0`, including a `[1, 32]` MXFP8 block);
  the `[32, 32]` expert block has to be checked, not assumed.
- Two engram tables are ~189 GiB in FP8, before any copy, and host RAM is
  251 GB total with 116 GB available. A BF16 shadow is 378 GiB. Neither table
  fits host memory, so §8's "place the 110.6 GB engram table in host memory"
  understates the measured size and cannot work for two layers: the engram
  tables have to stay on NVMe, mmap'd and paged, with a bounded hot-row
  cache in VRAM. Materializing the table is not an option at any dtype.
- The `wkv` table (0.15 GiB per layer) and the `hc_*` hyper-connection
  parameters are new tables the arch crate does not have: `engram` appears
  nowhere under `crates/hipfire-arch-deepseek4/src`.
- A DeepSeek serve remains a feature project: carrier, engram, `hc_*`,
  DSpark, index attention and compressible attention are all missing.

## 9. Quantization comparison and selection

### What exists

Qwen3.8-Flash-Next native artifact:

- routed experts gate/up `MQ4G256V2` (qt 44) and down `MQ4G128V2`
  (qt 53);
- `lm_head` `MQ6G256V2` (qt 47);
- trunk attention/GDN `Q8F16` by default, `MQ6G256V2` under
  `HIPFIRE_QWEN4_TRUNK_TIER=mq6`;
- PLE rows `Q8F16`, 54.4 GB;
- hyper-connection mixers and the MTP connector in BF16;
- 4-bit experts in the pinned XTS artifact are GPTQ-solved.

### GSQ + RCO

The ista-daslab GSQ+RCO checkpoints under `/data/ai/text` are GGUF. Their
low-bit experts are 2-bit-class (`IQ2_XXS`), and the engram table is a
separate `IQ4_NL` GGUF. They target llama.cpp-style execution, not hipfire
HFQ. hipfire refuses GGUF weights, so GSQ+RCO is not a drop-in option and
its bpw cannot be compared with MQ4 XTS on this stack.

The transferable ideas are:

- **rotation before quantization**, which hipfire already uses through FWHT;
- **grouped scaling**, which hipfire uses through per-128 groups;
- **sparse outlier handling**, which MQ4 XTS already approximates;
- **keeping cold tables at lower precision**, which is relevant to engram
  rows and PLE rows, not the hot trunk.

The best balance for Qwen3.8-Flash-Next is the existing native layout:
MQ4 experts, MQ6 head, Q8 trunk and PLE. Raising the trunk to MQ6 is a
quality lever, not a speed lever, and it is already selectable with
`HIPFIRE_QWEN4_TRUNK_TIER=mq6`. Lowering PLE to Q4 is available with
`hipfire ple derive --format q4`, but its evidence is a gfx1151 point
estimate, not a gfx1201 paired result; do not use it for a speed claim.

### Dequantization target

The request was: q6 should dequantize to native fp8 rather than BF16; q2
should dequantize to native int4. The second half is not implementable on
RDNA4: the WMMA matrix units expose FP8, FP16 and INT8 operands, not an
INT4 matrix operand. A 2-bit MQ2-Lloyd weight is decoded through its
four-entry fp16 codebook and stays in registers/fp16; it is not widened to
BF16 for a GEMM.

What already exists:

- `gemm_mq6_fp8.rs`: native-FP8 prefill GEMM for MQ6G256V2 on exact
  gfx1201 (env `HIPFIRE_GFX12_MQ6_FP8`). MQ6 codes decode in-register
  into E4M3 WMMA operands; no weight is widened to BF16.
- `gemm_mq6sym_i8.rs`: symmetric-MQ6 x A8 trunk route, also without a
  BF16 shadow.
- `MQ4G256V2` experts consume packed codes through a `MQ4` x `I8/IU4`
  route with an f32 partial, not a BF16 shadow.
- Q8 trunk KV is consumed by the attention kernels as Q8; BF16 is not on
  the hot path.

So no new dequant lever is needed for the hot path. The missing lever is
for cold engram tables and cold experts: when they are host-mapped, do not
materialize a BF16 copy; read the packed rows and convert only the rows a
request touches. A BF16 shadow of a 110.6 GB engram table would defeat
the offload. This is a code change in the cold load path, not a
configuration toggle. Do not claim a q2->int4 gain: it cannot be built on
this hardware.

### Fresh quantization

A lower-bit fresh artifact is not the fast path on gfx1201. The measured
ladder says `mq2` is rejected (WT2 KLD 12.4-13.2, incoherent serve text).
`mq3` is faster than `mq4` in decode (37.6 vs 33.2 tok/s on the 27B
control), but `mq3-xts` has only a gfx1100 route plan. The pinned MQ4 XTS
artifact is therefore the fastest admitted Flash-Next layout, not an
unexplored default.

A fresh RTN MQ4 XTS from `/data/ai/text/Qwen3.8-Flash-Next` was attempted
and refused before writing a tensor: the source directory holds
`mtp-model-*.safetensors` shards that `model.safetensors.index.json` does
not name, and the streaming pack rejects that directory. No output
artifact was written; the empty output directory was removed.

Even with the MTP shards excluded, the RTN result has the same MQ4 byte
layout as the pinned artifact but weaker experts (the pinned experts are
GPTQ-solved). That is a quality A/B at equal speed, not a speed win. Do not
run the 267 GiB read and 125 GB write for a speed claim.

If someone still wants the quality A/B, the real command needs the GPTQ
records from `hipfire-quantize qwen4-gptq3 solve --out DIR` and
`--qwen4-expert-codes DIR`. The source-index/MTP refusal is the first
blocker; the missing calibration is the second.

## 10. Mixed TP and prefill/decode split

Current admission: `topology.ep` requires `pp = tp = 1`, so EP and TP do not
mix. A TP2 or TP4 prefill group beside an EP2/EP4 decode group is not a
supported topology today.

The candidate designs, in order of implementation cost:

1. **EP8 static, no TP.** The only admitted 8-GPU mode. It loads at 256k
   and has +10.4 GiB per rank. The open issue is the first-forward wedge.
2. **EP4 balanced, no TP.** Balanced ownership is admitted up to four ranks.
   It is a quality of ownership experiment, not an 8-GPU throughput mode.
3. **TP2 or TP4 for the trunk, EP4 for experts.** Requires separating the
   trunk shard from the expert shard and relaxing the `tp = 1` admission.
   The trunk is 4.37 GiB per rank; attention/GDN is replicated in EP8, so a
   TP pair could halve the replicated trunk compute and bytes. This is the
   most plausible prefill win, but it is a carrier change.
4. **Prefill group / decode group.** Requires KV transfer between two
   process groups and a request router. No such route exists in `serve`.
   Do not claim it.

For decode, EP8 has an 8-way all-reduce per layer. A TP2 group would
reduce over two ranks for attention, but experts still need the EP group.
The two axes cannot be composed until the carrier admits both.

## 11. External repository scan

Inspected under `/data/git` on 2026-12-05. These are source and design
findings, not hipfire measurements.

| Repo | Finding | Transfer to hipfire | Action |
|---|---|---|---|
| `r9700-stack` | Four-card GLM runs: `amdgpu.mes_log_enable=1` removes `INVALIDATE_TLBS` timeouts with throughput unchanged; `gpu_recovery=0` contains a hang under vfio passthrough; launch is a `dev_setup.sh` that preflights self-path and model. | Link/root-port validation, a startup budget log, and the MES finding. | Correct this file and guard; already carried `mes_log_enable=1` and still wedged, so no new flag. |
| `radiance` | Two-card decode engine with TTFT and eight streams, strict request validation, precomputed startup budgets, and only-native format paths. | Per-request startup budgets and the unknown-field refusal before allocation. | Adopt in the candidate configuration check; no measured EP8 result exists. |
| `Strata` | `STRATA_SPLIT_OWN`, `STRATA_KV_PREFETCH`, `STRATA_PIPELINE_WINDOWS`, `STRATA_SPLIT_CHUNK16K`, `DISJOINT_EXPERT_CACHE`, `KV_PREFETCH`, `VRAM_ELASTIC`, `BATCHED_DMA`. | Per-rank prompt/KV ownership, host-to-device KV prefetch overlap, speculative pipeline windows, 16k prefill chunks, batched KV DMA, and disjoint expert cache tiers. | New code experiments; not reachable by config on this EP8 route. Prefill chunk rows is the cheapest first A/B. |
| `llama.cpp` | GGUF quant formats and `-sm` layer scheduling. | Host/device row placement model. | Not directly usable: hipfire refuses GGUF weight input. |
| `ROCmFPX` | gfx1201 probing, channel tests, `FEAT_DPM_TWEAK`, `SNAPSHOT_HANDLER_ASYNC`, and a DeepSeek V4 ROCmFP4 port that keeps routed experts in native packed MXFP4. | Arch-specific validation and the rule to keep native packed experts rather than requantizing them. | Repeated below in section 9; do not wrap its GGUF artifact. |

No external repo was built, no code was copied, and no performance claim
from those repos is repeated here.

## 12. Experiments after a clean boot

Stop at the first failed gate. Do not run the next case on a wedged GPU.

1. **Boot and reset.** Reboot with the current kernel line; it already
   carries `amdgpu.mes_log_enable=1`, which external evidence says fixes
   `INVALIDATE_TLBS` timeouts and did not help here. Confirm `rocm-smi`
   reports 0% on all eight GPUs and no stale process. If a GPU is still
   busy, run `scripts/serve/r9700-wedge-guard.sh --reset` from a normal
   login shell; reset needs root.
2. **Small-context EP8 control.** 32k, one prompt, `--spec off`, 8 tokens.
   Measure load time and first-token time. If it wedges, capture the GPU
   use map and the kernel-log lines, then stop.
3. **Disable the gathered QSA WMMA gate.** Repeat the 32k control with
   `HIPFIRE_QWEN4_QSA_WMMA_GATHER=0`. The gate-disabled run produced
   8 tokens at 1.80 tok/s with no wedge. §3.9 then shows the wedge is the
   PeaceMaker builder image and not the gathered algorithm, while removing
   it costs 12.7× decode. Do not promote the fallback as the default; fix
   the PM image or leave the gate off with peers on. See §3.4 and §3.9.
4. **Full 256k serve trial.** One fixed slot through the systemd unit,
   memory clock pinned at 1,258 MHz. Send a near-256k prompt and 16 tokens.
   The server answers HTTP 200/role at 15.0 s; the first content token
   arrives at 1,706.9 s and the request finishes at 1,707.5 s (215,712
   prompt tokens). That is ~126.4 token/s prefill and 28.8 token/s decode.
   All eight GPUs are idle afterwards; no reset. This is a prefill result,
   not a usable 256k rate. §14 then cuts the same class of request to
   341.6 s by raising the prefill chunk to 24,576 rows.
5. **Isolate the collective.** With the gathered gate off, compare 32k
   at `HIPFIRE_EP_PEER_ALLREDUCE=0` and `1`: RCCL gave 1.80 tok/s and
   the legacy unrooted peer gave 3.20 tok/s. With the gate on, both
   transports wedged; the gate is the required variable for the peer
   path. See §3.5.
6. **Concurrency.** Blocked on this release: one fixed slot is all EP8
   serve offers. Test one session at a time; test eight sessions only
   after upstream multi-slot EP support exists. See §5.
7. **Prefix sharing.** Blocked: `prefix_cache:false` on this route. A
   same-prefix comparison is a code change, not a config toggle.
8. **Host swap.** Blocked: multi-slot requires pp=tp=1; the parked-session
   plan cannot run on EP8. Keep it as an upstream feature request.
9. **Architecture variants.** Only after the AR path is stable:
   EP4 balanced, EP8 static, `HIPFIRE_QWEN4_TRUNK_TIER=mq6`. The
   architecture or prompt bytes must be recorded with every result.
10. **DeepSeek engram feasibility.** Not before an engram carrier exists.
   A host-mapped engram prototype can be measured on one GPU without the
   full model, but a full DeepSeek serve is blocked by the missing
   implementation.

Every timing claim needs a fresh process, interleaved arms, and the
prompt md5. The 32k and 256k figures in §3.4–§3.7 meet those conditions
on prompt md5 `4800a2ddde4312e40d692bd4d6ac193f`; they are short-prompt
decode measurements, not full-context throughput.

## 13. Validation record (2026-12-05)

- `bash -n` passes for `scripts/serve/hipfire-serve-instance.sh` and
  `scripts/serve/r9700-wedge-guard.sh`; `sh -n` passes for the wrapper's
  `/bin/sh` shell. `shellcheck` is not installed here.
- `systemd-analyze verify deploy/systemd/hipfire-serve@.service` prints
  nothing.
- A fake profile (`XDG_CONFIG_HOME`, fake `HIPFIRE_BIN`) produced exactly
  `serve --model … --max-seq 262144 --spec off --continuous-batch-size 1
  --idle-timeout 0` with `EP=8`, both peer variables on, `GATHER=0`,
  `PREFILL_ROWS=4096`, `MULTI_SLOT=0` and `HSA_PTR=1`.
- `systemctl --user start hipfire-serve@qwen38-flash-next-ep8-256k`
  reported active with `LimitMEMLOCK=8388608` and logged
  `idle eviction: off (--idle-timeout=0)`.
- A near-256k prompt over HTTP against that unit with the memory clock at
  1,258 MHz returned HTTP 200/role at 15.0 s, first content at 1,706.9 s
  and 16 tokens by 1,707.5 s: 126.4 token/s prefill, 28.8 token/s decode.
  `systemctl --user stop` then left all eight GPUs idle and
  `scripts/serve/r9700-wedge-guard.sh --check` exited 0.
- `./scripts/no-gpu-ci.sh` passed 1,049 tests and failed three. The same
  three fail on pristine `beta` at `164520f44`: two Qwen4 shadow-plan tests
  in `tests/test_redline_daemon_harness.py` and the gfx12 census hash in
  `scripts/test-pm-rdna-xml.py`. They are not caused by the serve
  artifacts.

## 14. Prefill chunk size is the long-context lever (2026-12-05)

`HIPFIRE_PREFILL_CHUNK_ROWS` (`gpu_forward.rs`, `explicit_prefill_chunk_rows`,
rounded down to 256-row tiles) decides how many rows one prefill forward runs
and exchanges. The 4096-row default is a leaf-short-prompt choice; at long
context it costs 3–5× the prefill time of a single large chunk.

Material: `/data/ai/text/qwen3.8-flash-next-hfq-q8ple/…-base.mq4-xts`, EP8,
gather off, peer all-reduce on, PM builder image off, memory clock 1,258 MHz.
Prompt 21,504 tokens from `/tmp/opencode/prompt-24k.txt`; 16 tokens, greedy.

| Requested chunk | Accepted chunk | Forward chunks | TTFT |
|---|---|---|---|
| 4096 (default) | 4096 | 6 | 84.96 s |
| 8192 | 8192 | 3 | 29.29 s |
| 16384 | 16384 | 2 | 18.45 s |
| 24576 | 24576 | 1 | 18.39 s |

The 24576-row chunk is 4.6× the prefill throughput of 4096 on the same
prompt (1,170 vs 253 token/s). `HIPFIRE_PREFILL_MAX_BATCH` does not cap the
chunk: `HIPFIRE_PREFILL_MAX_BATCH=2048` alone still ran 6 × 4096 rows and
returned the same 84.94 s.

At 16384 and 24576 rows every rank still keeps 49 of 49 expert layers
resident (`reserve` grows 9.47 → 12.18 GiB, headroom stays +7.60 GiB), so
the larger chunk does not cede experts or move the route.

Near-256k through the serve route with `HIPFIRE_PREFILL_CHUNK_ROWS=24576`,
prompt 744,660 bytes → 213,491 prompt tokens (md5
`72616eeaa218cd980c25d91a6ca1143c`), 16 tokens:

- TTFT **341.6 s**, wall 342.3 s, prefill **626.8 token/s**, decode 22.4
  token/s. The 4096-row route took 1,706.9 s on a comparable prompt
  (§3.8): **5.0× less latency** end to end.
- Prefill throughput is lower at 256k (626.8) than at 24k (1,170) because
  each row's attention cost grows with the prefix; 626.8 is the honest
  256k figure.
- Still thinking-only: `finish_reason: length`, `content: ""`.
- All eight GPUs idle after, `hipfire stop` clean, no reset.

Action: raise `configs/serve/qwen3.8-flash-next-ep8-256k.env` and the unit
wrapper to `HIPFIRE_PREFILL_CHUNK_ROWS=24576` (keep 4096 as the short-prompt
floor only if a future load cannot admit the larger chunk: the rung search
falls back by itself). Re-pin the 256k timing row to 24576 rows.

### The unit route at 24,576 rows (2026-12-05)

The installed profile and unit carry `HIPFIRE_PREFILL_CHUNK_ROWS=24576`. Start
it with `systemctl --user start hipfire-serve@qwen38-flash-next-ep8-256k` after
installing `configs/serve/qwen3.8-flash-next-ep8-256k.env` as
`~/.config/hipfire/serve/qwen38-flash-next-ep8-256k.env`.

The unit then logs `prefill chunk: 24576 rows (requested 24576)`, the serve
process reports `Max locked memory unlimited unlimited`, and the same near-256k
prompt (213,491 tokens) reaches its first token at 345.7 s: 621.1 token/s
prefill, 16 tokens, `finish_reason: length`, all eight GPUs idle after
`hipfire stop`.

`LimitMEMLOCK=infinity` in a unit is clamped to the user manager's inherited
hard limit. The systemd manager on this host carried the 8 MiB built-in
(`DefaultLimitMEMLOCK=8M`, logind and the user manager at 8,388,608 bytes),
so the unit saw 8 MiB even when it requested infinity. Raising the user
manager's hard limit (`prlimit --pid <user manager> --memlock=unlimited:unlimited`)
and persisting `DefaultLimitMEMLOCK=infinity` in
`/etc/systemd/system.conf.d/zz-memlock.conf` makes the request effective
after `systemctl daemon-reexec`. The guard warns on the asker shell's limit,
not on the unit's: a check from a shell started before the change still
reports 8 MiB.

The load logs `kernels: WARNING unplanned kernel qwen4_moe_sym_check_gfx1201`
(and `qwen4_mq6_sym_check_gfx1201`) bound lazily during load on the predicted
fallback route plan. The route runs; the warning is a plan gap for the
symmetry-check kernels, not a wedge. Do not treat it as a failure.

### Full-context decode at near-256k (2026-12-05)

The same request with `chat_template_kwargs: {"enable_thinking": false}` and
128 tokens returns content instead of spending the budget on thinking:

- 213,493 prompt tokens, wall 350.4 s, `finish_reason: length`.
- TTFT 345.9 s → prefill 620.8 token/s.
- Decode 22.4 token/s (128 content tokens in the remaining 4.5 s).
- Content is coherent (it describes the codebase), so this is a real decode
  rate, not an attractor failure.

At 24k context the same route decodes at 31.8 token/s, so full context costs
30% of decode and 4.5× of prefill time. The short-prompt 32k ceiling of
3.3 token/s in §3.5 was a thinking-budget artifact of an 8-token cap, not a
decode ceiling: the route decodes at 22–32 token/s when the model is allowed
to answer.

### Concurrency on the EP8 route does not batch (2026-12-05)

`serve.vmm_batch` admits lane batching on a **single card only**
(`docs/SERVE.md` § Flash-Next exact lane batching: "On a single GPU …
EP2 lanes are unchanged"). No lane store is staged for an EP8 load, so the
route serves one request at a time.

Measured through the installed unit with `HIPFIRE_BATCH=8`
(`--continuous-batch-size 8`) and `serve.vmm_batch` left off:

| Concurrency | Wall | Lanes |
|---|---|---|
| K=1, 12,728 tokens | 35.5 s | 1 |
| K=8, 12,728 tokens | 234.8 s | 8, finishing 29.4 s apart |

The eight lanes finish at a fixed 29.4 s spacing, so they are serialized:
concurrency multiplies latency and adds no aggregate throughput (80 output
tokens in 234.8 s). At this context the prefill, not decode, dominates the
latency either way.

Two consequences:

1. A 256k-context throughput target on 8 cards is a **latency** question,
   not a batching one, until EP lane batching exists. The per-session decode
   of 22.4 token/s is the aggregate too.
2. Testing lanes needs one visible card (`HIP_VISIBLE_DEVICES` restricted to
   one, not `HIPFIRE_TOPOLOGY_EP=1`, which still reserves all eight), and
   the full model does not fit one card without host offload.

The guard also reports the kernel recovery parameters are still not applied:
`amdgpu.lockup_timeout` unset, `amdgpu.mes_watchdog_mode` unset,
`amdgpu.gpu_recovery=-1`. The installer script exists and has not been run.

### Discrepancy versus r9700-stack (2026-12-05)

r9700-stack reaches 222.9 tok/s single-stream on Flash-Next (TP4, MTP-3,
`notes/decode-step.md`, `notes/release-v0.4.3.md`); hipfire measured 31.8
before this pass. `199 / 31.8 = 6.26x`, and it is the product of two
factors: their 16.4 ms step against our 31.4 ms token (1.9x) and their 3.26
tokens a step against our 1 (3.26x). `1.9 x 3.26 = 6.2`.

1. **Speculation was off by policy.** `scripts/serve/hipfire-serve-instance.sh`
   hard-coded `--spec off` while the qwen4 bundle already loads an MTP head
   (159.4 MiB/rank, `native MTP on`). `HIPFIRE_SPEC=mtp` changed the
   installed profile: 12,728-token chat now decodes **74.2 tok/s** (TTFT
   29.3 s, 434 tok/s prefill) against 31.8 with 620 tok/s prefill, so the
   MTP head charges prefill and buys 2.33x decode. They run MTP-3 (three
   draft tokens, 3.11 tokens/step, 90 % acceptance at 12.7k); we get ~2.3.
2. **Their step is 16.4 ms against our 31.4.** It is 11.4 ms of kernel
   time and ~5 ms of node cost: 1,766 kernels replayed from a HIP graph at
   2.9-3.1 us a node against 10.7 us eager. Our decode is ~882 eager
   launches (six experts x three projections x 49 layers) = ~9.4 ms of launch
   overhead alone, and Redline is not admitted on multi-device EP8.
3. **Their MoE is one grouped GEMM a layer** (2 launches, 2.65 ms, near the
   HBM ceiling); ours is per-expert GEMV. Their fp8 hyper-connection decode
   GEMMs cut a 3.48 ms bf16 term, they fuse activation quant into the
   dense fp8 GEMM (96 launches/step), and they run the shared expert on an
   aux stream (0.82 ms overlapped).
4. **Collectives:** they graph-time a four-rank two-shot all-reduce with
   calibrated cutoffs (1.25 ms a step) against our eight-rank peer
   dispatch+combine per layer.

Order: MTP-3 width, then the grouped MoE decode GEMM, then replay on the
multi-device route.

## 15. DFlash 2 drafter: built, measured on one card, refused on EP8

The HF DFlash 2 draft (`incoai/Qwen3.8-Flash-Next-DFlash2`) is now staged
and converted: `dflash_convert --mq4v2` reads the 1.2 GB BF16 safetensors
(81 tensors, 0.603 B params) and writes
`dflash2.mq4v2.hfq` (483.87 MiB, block 8, target layers [5, 15, 25, 35, 45],
hidden 5 x 2560) beside the base in the `-hfq-q8ple` directory.

**One card (gfx1201, `topology.ep = 1`, host-placed experts, D2 default),
24k prompt, 160 tokens, thinking off:**

| Drafter | tau | decode tok/s | TTFT |
|---|---|---|---|
| DFlash 2 (`--spec dflash --model-draft dflash2.mq4v2.hfq`) | 3.08 | 29.4 | 6.80 s |
| MTP (`--spec mtp`, K auto) | 4.13 | 35.1 | 6.55 s |
| AR (`--spec off`) | - | crashed | - |

So on the route that admits it, DFlash 2 trails the native MTP on both
acceptance and step time: a block of 8 draft tokens at tau 3.08 does not beat
the MTP head's 4.13 on this trunk. The single-card prefill (24k in 6.8 s,
about 3,530 tok/s) is the D2 host-placed-expert route, not the EP8 one.

**`--spec off` on one card crashed** in the retained (Redline) replay:
`Qwen4 retained replay failed: HSA ...` then `GPU memory fault (HIP error 700)`
after `Qwen4 GPU forward invalid input`. GPUs idle afterwards, no wedge, no
reset needed. See §17: the automatic retained default is now fail-closed for a
Qwen4 AR load, so the AR baseline runs on HIP.

**EP8 refuses DFlash by policy, not by primitive** (`carriers.rs`
`qwen4_ep_option_refusal`): expert parallelism admits native MTP only, because
the drafter is the single-device program. DSpark and n-gram are refused the
same way. The EP8 work item is therefore a replicated DFlash 2 drafter: one
drafter copy per rank (483 MiB), per-rank target-layer capture (the dense
layers are replicated and the MoE result is gathered to every rank, so captures
are identical), and an EP verify at `dflash_block <= 4` so the verify window
fits the EP row window native MTP already uses. Draft tokens are deterministic
across ranks, so the replicated drafter is sound if the verify stays at or below
that window; wider proposals need a wider EP verify first.

## 16. DSpark drafter: the artifact exists, the loader does not

A DSpark drafter for this exact trunk exists
(`shadowpa0327/Qwen3.8-Flash-Next-DSpark`, 1.33 GB BF16, architecture
`DSparkDraftModel`): block 7, target layers [1, 12, 23, 34, 45], markov head
rank 256 (`vanilla`), confidence head with markov
(`confidence_head_alpha = 1`), projector `dspark`. It is staged at
`/data/ai/text/qwen3.8-dspark-bf16`.

`dflash_convert --mq4v2` accepts it and writes a 336.80 MiB artifact, but the
load runs of that artifact say:

```
qwen4: DFlash2 speculator: draft '...' is a legacy DFlash draft (no candidate
selector); this target runs DFlash2 drafts only.
```

So the converter loses the DSpark candidate selector: the confidence and markov
heads are not part of the DFlash2 artifact format the Qwen4 runtime reads. The
Qwen4 crate has no DSpark implementation at all — `expert_cache_config.rs`
only refuses DSpark speculation (line 244) — and the existing `load_dspark`
paths are DeepSeek V4 and Inkling2 only. DSpark on Qwen3.8-Flash-Next is a
new loader + selector (markov head, confidence head, `main_proj`), not an
artifact drop-in. Work item, not a measurement.

## 17. The retained AR tape does not replay on this artifact (2026-12-06)

Upstream `1464c2f74` armed the Qwen4 plain-AR retained body for every pinned
production profile and measured 72.55 -> 109.76 tok/s on the 35B-A3B profile
at ctx 128. On this host, the Flash-Next MQ4-XTS base plus Q8 PLE rows takes
the same cell and **fails at the first replayed packet**:

```
[redline] enabling fail-closed retained default on gfx1201
         (model_arch=qwen4, drafter=off, transport=pm4)
[redline] qwen4 capture census: computed=973 recorded=973 unique_kernels=28
          sequence_hash=0631faec266c55ed
[redline] PM4 tape binding layouts: launches=967 typed=973 untyped=0
[redline] qwen4 retained body prepared: transport=pm4 dispatches=967
HIPFIRE_REDLINE_QUEUE_TIMEOUT ... queue_id=5 active=false
                          read_index=0 write_index=1 depth=1 last_packet_id=0
hipfire: GPU memory fault (HIP error 700) ... qwen4_ar forward_token decode
  failed: ... Qwen4 retained replay failed: HSA signal ... did not complete
  within 5s (reset_qwen4_recurrent: ... hipMemsetAsync: an illegal memory
  access was encountered)
```

`read_index=0 write_index=1` says exactly one packet was written and none
completed: the first replayed dispatch never signalled. The following
`hipMemsetAsync` then reports the fault the queue left behind.

What it is not:

- Not the gathered QSA PeaceMaker image. The same crash happens with
  `HIPFIRE_QSA_GATHER_PM=0`; the hipcc gather twin binds lazily and both do
  `indexed_attention_kv_f16vb_fp8` and `indexed_attention_gathered_wmma_f16`.
- Not the KV storage. `HIPFIRE_KV_MODE=q8` crashes identically.
- Not the prompt or context. A 1-token `Say ok` prompt at `--max-seq 4096`
  crashes the same way, so no prefill geometry is involved.
- Not the transport choice. `HIPFIRE_REPLAY_BACKEND=hip` answers every prompt,
  AR included, on the same load.

So the one-row Flash-Next tape is the difference. Upstream's receipt is on a
different profile (35B-A3B, no PLE rows), and `retained_redline_default`
cannot see which profile a load is, so the automatic cell is now refused for
any Qwen4 AR load. `replay.backend = "redline"` still selects it for an
operator who wants the 35B receipt, and the cell can be re-armed when the tape
replays here.

Measured cost of the workaround, one card, 86 KB / 21.5k-token prompt
(md5 `61817445a2a667713911331b531ed286`, `benchmarks/prompts/bare_factual.txt`
repeated), greedy, 64 tokens, thinking off, `--max-seq 32768`:

| Spec arm | Route | tau | tok/s | TTFT |
|---|---|---|---|---|
| `off` | HIP (fail-closed default) | - | 21.2 | 4.24 s |
| `mtp` | HIP + native MTP | 2.71 | 28.6 | 4.55 s |

AR is 74 % of the MTP rate at this context, and MTP's tau of 2.71 (against
4.13 on the earlier 22k prompt) shows acceptance is prompt-dependent, so the
tau number must always travel with its prompt.

The retained AR lever stays on the list as the largest single-card decode
item: upstream's 1.51× AR gain, plus removing ~10 µs of launch cost per
kernel that the eager step pays ~882 times. Reproducing the tape failure on
this host is the prerequisite, and the local fixture set cannot separate
"Flash-Next profile" from "this host": the 35B-A3B artifact is not staged.

## 18. Speculation depth is flat on EP8, and the grouped route is unreachable at C=1 (2026-12-11)

The staged build was re-pulled from the registry on 2026-12-11 after the
Dec-10 deletion: `qwen3.8:flash-next` pulls `qwen3.8-flash-next-base.mq4-xts`
(70.89 GB) plus `qwen3.8-flash-next.ple-q8` (54.40 GB), and the PLE row file is
hard-linked to the loader-named `…base.mq4-xts.ple-q8`. The route is EP8,
gather off, peer all-reduce on, `HIPFIRE_PREFILL_CHUNK_ROWS=24576`,
`HIPFIRE_IDLE_TIMEOUT=0`, memory clock 1,258 MHz. Load took 104.7 s and the
summary line reads `spec: qwen4 native mtp K=7, n-gram copy lane on`,
`placement: experts: fully resident`.

`HIPFIRE_SPEC=auto` does not arm MTP on this route: the load logs
`spec: off (DFlash off: speculation.dflash=off; MTP off: pp/ep topology
(explicit --spec mtp arms it))`. Every arm below therefore sets `HIPFIRE_SPEC`
explicitly.

Material: `benchmarks/prompts/bare_factual.txt` repeated to 86,000 bytes
(md5 `e4e70189203848e36bd4ff2f7432f12d`), 19,316 prompt tokens, greedy,
thinking off, 64 content tokens; `benchmarks/clients/decode_probe.py`.

### 18.1 Draft depth (one load an arm, 2026-12-11)

| Arm | `HIPFIRE_SPEC` | `HIPFIRE_MTP_K` | `HIPFIRE_MTP_NGRAM` | run 1 | run 2 |
|---|---|---|---|---|---|
| plain AR | `off` | deleted | `off` | 38.98 | **40.20** |
| native MTP | `mtp` | 3 | `auto` | 59.99 | **76.87** |
| native MTP | `mtp` | 5 | `auto` | 52.90 | **76.14** |
| native MTP | `mtp` | 7 | `auto` | 59.90 | **75.08** |
| native MTP | `mtp` | 7 | `off` | 54.40 | **76.26** |

Run 1 is the first request after a fresh load and reads 8-28 % low: it pays the
first-touch kernel binds and page-in, so only run 2 is a decode sample. Depth 3, 5
and 7 land within 2.4 % and the n-gram copy lane within 1.6 %, so **depth is not
the lever**: the `mtp auto` chooser starts a fresh prompt at `min(3, cap)` and
nothing above three drafts is redeemed at 19.3 k.

### 18.2 The load-counted AR/MTP comparison (2026-12-11)

Eight fresh loads, ABBA order `ar mtp mtp ar mtp ar ar mtp`, one throwaway request
and one timed request a load:

| arm | loads (decode tok/s) | median | spread |
|---|---|---|---|
| plain AR | 40.07, 40.14, 40.15, 40.17 | **40.15** | 0.25 % |
| native MTP K=7 | 70.75, 73.78, 75.16, 76.29 | **74.47** | 7.3 % |

**MTP is 1.855× plain AR, bootstrap interval [1.762, 1.900]** (4000 resamples of
each arm's four loads). The AR arm is the non-speculating one, so its tight spread
is the expected shape; the MTP spread is 7.3 %, which is what acceptance noise
looks like.

The step cost accounts for the whole gain, and both halves are measured:

- AR commits one token a step: `1 / 40.15 = 24.91 ms`.
- MTP commits `tau + 1 = 3.2` tokens a window (the request log reads
  `64 tok, 20 windows`, gateway `tau` 2.15-2.32): `2.235 / 74.47 = 30.01 ms`.
- A verify window therefore costs **1.20×** an AR step for **2.24 tokens**, and
  `2.235 / 1.204 = 1.855`. Prefill and client time are outside the number
  (ttft 0.04 s on a warm prefix).

Two corrections to earlier sections:

- Run 1 of an MTP load is 20-31 % below run 2 (52.2-57.1 against 70.75-76.29),
  so the throwaway request matters for the speculation arm and hardly at all for AR
  (later AR run 1s are 38.86-38.95 against 40.07-40.17).
- Host load does not explain decode here: slots 4 and 7 ran at load average 13.07
  and 8.88 and AR decode stayed at 40.14-40.15. The load is recorded so a dirty
  load is visible, not to excuse a number.

`tau` fell from 2.32 to 2.15 across the block, so the depth in use is 2.15-2.32
rather than the 2.71 the single-card run reported; the per-request log line and the
gateway summary agree on it.

### 18.3 The grouped routed-MoE route is unreachable at C=1

It is the `9..=64`-row window (`bundle.rs:6534`, `gpu_forward_lanes.rs:1963`), while
`mtp_k` is capped at `qwen4_row_exact_verify_rows(gpu)` − 1 = 7 on gfx1201
(`gpu_forward.rs:338`), so a verify window is at most 8 rows: one row short of the
grouped class. At C=1 both AR and MTP therefore run the ≤ 8-row serial MoE groups
(one pass a layer either way), and reaching the grouped route needs C ≥ 2 lanes on a
single card or a wider verify-row cap first. That is why the depth sweep is flat:
the launch structure does not change between depth 3 and 7.

### 18.4 Prefill: the Dec-5 rate does not reproduce, and the route is excluded

The served route prefills 19,316 tokens (20,321 by the daemon's count) in 37.5 s
and 213,491 tokens in 345.7 s. The `hipfire run` route on the identical prompt
and flags reads `ttft=32.4 s` (598 tok/s), so served and `run` agree within 16 %
and the earlier "served is 2.3× slower than `run`" claim was a cross-build
comparison, not a route difference. Both routes are correct; the number to explain
is that **§14 measured 18.39 s at 21,504 tokens (1,170 tok/s) with the same
shape, which is 1.76× the rate measured today**.

Swept today, one `hipfire run` a setting, 20,321-token prompt, chunk 24576:

| Setting | TTFT |
|---|---|
| chunk 4096 (default) | 114.8 s |
| chunk 24576 | 32.4 s |
| chunk 24576, `--max-seq 65536` | 32.5 s |
| chunk 24576, `--max-seq 24576` | 32.4 s |
| chunk 24576, `--kv-backend legacy` | 31.9 s |
| chunk 24576, gathered QSA PM image on | 32.4 s |

So the chunk lever holds at 3.5× (4096 against 24576), and four candidates are
excluded as the cause of the 1.76× gap: the KV context size, the KV backend, the
gathered QSA route, and the chunk count. Host load up to 13 and prompt-cache state
are excluded by §18.2 and by the throwaway-request data.

Two more facts narrow it further:

- The only code change between the §14 measurement (`a117b55a3`) and today is
  `crates/hipfire-runtime/src/config.rs` (the Qwen4 retained-AR admission guard,
  which returns `false` for `ep != 1` before any Qwen4 rule runs). `beta` has not
  moved since `a117b55a3`, so **the tree cannot account for the gap**: it is the
  artifact, the route plan or the host.
- Per-row cost scales superlinearly with the prompt even in a single chunk:
  4,064 tokens → 13.9 s, 8,128 → 15.4 s, 20,321 → 32.4 s. The marginal cost
  per 1k tokens rises from 0.36 s (4 k → 8 k) to 0.70 s (8 k → 20 k), so the
  residual is per-row work that grows with the prefix, i.e. attention, and the
  zero-row intercept is about 9 s a request.
- On the `run` route plain AR decodes at 0.9-6.2 tok/s, not the 40.15 the served
  route measures, so `run` is a valid prefill proxy and a misleading decode one.

Open after this section: the prefill regression needs the artifact's quant config
compared against §14's build (the Dec-5 file is deleted) and a per-kernel prefill
profile, which `rocprofv3` does not produce on this host (§15). The decode levers
are unchanged: the per-kernel launch cost on the multi-device route (Redline is
single-device) and the non-MoE kernels.
