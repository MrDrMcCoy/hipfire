# 8× R9700 throughput for Qwen3.8-Flash-Next at 256k — 2026-12-05

**Lifecycle:** `planned`

**Scope:** host `/data/git/hipfire`, 8× gfx1201 (R9700), Qwen3.8-Flash-Next
MQ4 XTS + Q8 PLE, 262,144-token context, DeepSeek V4.1 engram/KV residency,
systemd user unit, GPU-wedge guards, mixed TP/EP and quantization selection.

**Status:** the 256k EP8 path loads through rank 7 with headroom, but it has
not produced a first token, and the attempt left GPUs 1 and 2 busy after the
process exited. No throughput number is claimed. The current blocker is an
EP8 first-forward wedge, not a capacity shortfall. This file records the
evidence, the candidate configuration, the guards, and the experiments that
must follow a clean boot.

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

The missing `lockup_timeout` and disabled MES watchdog are relevant to the
wedge. The observed GPU busy state survived process exit, so a guard must
reset the GPU rather than only kill the process.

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
WMMA path is the wedge.

### 3.2 256k EP8: load reaches rank 7, then expires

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

The 256k capacity case is open, not disproved.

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

## 4. Candidate throughput configuration

This is the target, not a measured winner:

```bash
export HIPFIRE_TOPOLOGY_EP=8
export HIPFIRE_EP_PEER_ALLREDUCE=0
export HIPFIRE_EP_PEER_ALLREDUCE_DECODE=0
export HIPFIRE_QWEN4_EP_EXPERT_HOTSET=0
export HIPFIRE_SERVE_MULTI_SLOT=1

hipfire serve \
  --model /data/ai/text/qwen3.8-flash-next-hfq-q8ple/qwen3.8-flash-next-base.mq4-xts \
  --max-seq 262144 \
  --spec off \
  --multi-slot-paged \
  --swap-host-bytes 100000000000 \
  --swap-disk-bytes 2000000000000 \
  --swap-dir /var/tmp/hipfire-swap \
  --continuous-batch-size 8
```

The profile also exports four process-wide settings that `serve` does not
accept as flags:

- `HIPFIRE_PREFILL_CHUNK_ROWS=4096`: a 4,096-row ordinary prefill on exact
  gfx1201. The arch default is 4,096; the built-in generic value is 512.
- `HIPFIRE_OFFLOAD_EXEC=pcie`: host-mapped cold weights run on the GPU over
  the link. The alternative is `passback` for a measured CPU split.
- `HIPFIRE_SERVE_MULTI_SLOT_MAX_SESSIONS=8`: a hard cap of eight session
  table entries, instead of auto `max(64, 16 × slots)`.
- `HIPFIRE_SERVE_MULTI_SLOT_SESSION_TTL_SECS=3600`: parked sessions
  expire after an hour. The built-in value is already 3600.

The first is the main prefill lever. The last two bound parked-session
memory, but they are the least tested here because the model never reached
a request.

Why these values:

- `--max-seq 262144` is the target window and fits with +10.42 GiB per rank.
- `--spec off`: EP refuses MTP, DFlash, DSpark, and n-gram drafting.
- `--multi-slot-paged`: shared paged KV with prefix sharing and COW. The
  fixed slab route cannot hold a 256k session cheaply.
- `--swap-host-bytes 100000000000`: a 256k session is about 19.4 GB
  resident (303 MiB per 4,096 tokens for all layers); the host tier can
  park roughly five full sessions. The shipped 16 GiB default parks less
  than one.
- `--swap-disk-bytes 2000000000000`: cold parked sessions spill to disk
  rather than forcing a prefill on every turn. The 8 GiB default is too
  small for more than one 256k context.
- `--continuous-batch-size 8`: one lane per GPU for the first pass. A larger
  value is a later A/B, not a default, because EP8 already has a static
  expert split.

`HIPFIRE_EP_PEER_ALLREDUCE=0` selects the RCCL path. RCCL is installed
(`/opt/rocm/lib/librccl.so`). A 32k RCCL retry also wedged, but on GPU 2
alone rather than GPUs 1 and 2. The default stays `0` only as the
less-wedge-prone first trial; it does not remove the rank-local wedge.
Do not switch both variables without a control.

`HIPFIRE_QWEN4_EP_EXPERT_HOTSET=0` is explicit because EP ignores the
hotset. Leaving it unset is equivalent, but the explicit value prevents
a future loader change from applying a sidecar whose placement contract
differs.

## 5. Session residency and hot swap

The 256k KV working set is about 19.4 GB for one session. The host has
251 GiB total and 61 GiB free during this run; after the wedged run the
free figure is not a clean baseline. Plan for:

- one active session per rank set in VRAM;
- four to five parked sessions in pinned host memory;
- further parked sessions on disk.

Set this in the profile so the service sees it:

```bash
HIPFIRE_SERVE_MULTI_SLOT_SESSION_TTL_SECS=3600
HIPFIRE_SERVE_MULTI_SLOT_MAX_SESSIONS=8
```

The built-in auto cap is `max(64, 16 × slots)`, which is larger than the
host tier can hold, so an explicit cap keeps parked sessions bounded.
Prefix sharing keeps repeated system prompts from duplicating a 256k prefix;
without sharing, each session is a full 19.4 GB.

This is whole-session swapping, not page-level cold-KV demotion. A cold
KV page tier (hot pages in VRAM, cold pages in host memory, per-request
swap) does not exist in the EP route. The S1 `session_cache_bytes` host
snapshot path is disabled under EP because S1 is refused with EP. Treat
page-level cold KV as a code change, not a config toggle.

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
Restart=on-failure
RestartSec=30
TimeoutStopSec=45
KillMode=control-group
OOMScoreAdjust=-500
LimitMEMLOCK=infinity
LimitNOFILE=1048576
MemoryMax=90%
TasksMax=infinity

[Install]
WantedBy=default.target
```

`LimitMEMLOCK=infinity` requires a hard limit that the user may set; the
current shell reports 8 MiB. If systemd cannot raise it, the unit fails at
start. Check `systemctl --user show-environment` and the service's
`LimitMEMLOCK` before enabling the unit. The installer can set
`DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf` only with root.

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

The profile needs the binary path. Set `HIPFIRE_BIN` to the installed
binary, or build it with `cargo build --release --locked -p hipfire-cli`
and use `HIPFIRE_BIN=/data/git/hipfire/target/release/hipfire` in this
checkout. There is no `~/.hipfire/bin/hipfire` on this host yet.

Both scripts must be executable. The unit is verified with
`systemd-analyze verify deploy/systemd/hipfire-serve@.service` after
`chmod +x`; without the executable bit the unit fails with
`Permission denied` before it starts.

The guard runs before start and after stop. It is not a sandbox; it is a
fail-closed check and a best-effort reset.

## 7. GPU-wedge guard

Script: `scripts/serve/r9700-wedge-guard.sh`

Modes:

- `--check`: fail if fewer than eight GPUs, if a GPU is busy with no hipfire
  process, or if the kernel parameters are unsafe.
- `--reset`: reset any busy GPU with no hipfire process. Use
  `sudo -n rocm-smi -d N --gpureset`; if that is unavailable, print the
  exact reboot command and return 75.
- `--dry-run`: print the plan without resetting.

The guard observes:

- GPU count and architecture;
- `rocm-smi --showuse` after a settle delay;
- `/proc/cmdline` for `amdgpu.lockup_timeout`, `mes_watchdog_mode`, and
  `gpu_recovery`;
- the absence of a live hipfire process before a reset.

It does not reset a GPU while a hipfire process is alive. It does not
continue when only some of the eight GPUs are present.

Validation on this host:

- `--dry-run` passes when all eight GPUs are idle. After the host reboot the
  eight GPUs were 0% and the dry run exited 0.
- `--check` fails with `amdgpu.lockup_timeout is unset or not a number`.
  That is the intended fail-closed result; it also fails on the 8 MiB
  memlock limit.
- `--reset` could not run because `sudo` is blocked by the
  `no_new_privs` flag: `sudo: The "no new privileges" flag is set`.
  The unit's `ExecStopPost` best-effort reset has the same blocker here.

### Kernel command line

The current kernel has `amdgpu.gpu_recovery=-1`, `amdgpu.mes_watchdog_mode=0`,
and no `amdgpu.lockup_timeout`. For a large EP collective, an MES
hang-detection window of about 2.1 s is shorter than a valid 256k prefill
or an all-reduce. The recommended line is:

```
amdgpu.gpu_recovery=1 amdgpu.mes_watchdog_mode=2
amdgpu.lockup_timeout=60000 amdgpu.queue_preemption_timeout_ms=60000
```

`gpu_recovery=1` enables recovery. `mes_watchdog_mode=2` enables the
watchdog. `lockup_timeout=60000` gives a long kernel 60 s before it is
treated as hung. `queue_preemption_timeout_ms=60000` gives a large
collective the same room. These values are a hypothesis for the EP8 wedge;
they are not measured. Apply them in the bootloader, reboot, and repeat the
32k trial before the 256k trial.

Do not disable the watchdog to avoid the wedge. A disabled watchdog turns
a recoverable hang into a permanent busy GPU, which is what this run
produced.

The bootloader is systemd-boot and the current command line comes from
`/etc/kernel/cmdline`; `/boot/loader/entries` is not a writable source on
this host. Run the helper as root:

```bash
sudo /data/git/hipfire/scripts/serve/set-r9700-kernel-cmdline.sh
sudo systemctl reboot
```

The helper backs up `/etc/kernel/cmdline`, replaces the four parameters
without touching the `root=` and `lsm=` entries, and re-runs
`kernel-install add $(uname -r) /boot/vmlinuz-$(uname -r)` to regenerate
the boot entry. It has only been syntax-checked; this shell runs with
`no_new_privs`, so it cannot run as root.

### Memlock

The current shell reports `ulimit -l` 8,192 KiB. The unit requests
`LimitMEMLOCK=infinity`, which a user service can only raise if the user
manager has a hard limit above 8 MiB. With root, set in
`/etc/systemd/user.conf`:

```ini
DefaultLimitMEMLOCK=infinity
```

Then run `systemctl --user daemon-reexec` and restart the unit. Without
this, the systemd start fails before the guard. The same 8 MiB limit is why
a manual run needs `ulimit -l unlimited` from a login shell with a higher
hard cap; this session cannot raise it.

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
  session. The current multi-slot route swaps a whole snapshot, not pages.
- The `engram` table must be host-mapped or read through a bounded cache;
  a BF16 engram table does not fit any R9700.
- A fresh DeepSeek artifact cannot be produced from its GGUF source by
  hipfire; the source must be safetensors and the carrier needs an engram
  implementation first.

This is a feature project, not a serve flag.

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

The request is: q6 should dequantize to native fp8 rather than BF16; q2
should dequantize to native int4. The hipfire MQ6 and MQ4 kernels already
consume packed codes and scales directly. They do not widen the weight to
BF16 for the GEMM. For the Qwen4 experts, the native path is
`MQ4G256V2` × `I8/IU4` with an f32 partial, not a BF16 shadow. The
F16 weight shadow in the reserve exists for the paths that need a BF16
fallback, not for the hot GEMM.

No new dequant lever is needed for the hot path. The missing lever is for
cold engram tables and cold experts: when they are host-mapped, do not
materialize a BF16 copy; read the packed rows and convert only the rows a
request touches. A BF16 shadow of a 110.6 GB engram table would defeat
the offload.

### Fresh quantization

`hipfire-quantize --qwen4-flash-next` reproduces the native layout, but it
reads no GPTQ records and encodes routed experts with symmetric RTN. The
pinned artifact's experts are GPTQ-solved. A fresh RTN artifact from
`/data/ai/text/Qwen3.8-Flash-Next` is therefore not expected to match
the pinned artifact's quality, even at the same byte layout. Its value is
a controlled A/B of RTN versus GPTQ at the same speed, not a free
improvement.

The candidate command is:

```bash
hipfire-quantize \
  --qwen4-flash-next \
  --input /data/ai/text/Qwen3.8-Flash-Next \
  --output /data/ai/text/qwen3.8-flash-next-rtn-q8ple/qwen3.8-flash-next-base.mq4-xts \
  --threads 64
```

This path refuses `--format`, `--imatrix`, AWQ and tier flags. A quality
run needs GPTQ records from
`hipfire-quantize qwen4-gptq3 solve --out DIR`, then
`--qwen4-expert-codes DIR`; without records, the result is RTN.

Do not run this 267 GiB read and 125 GB write until the GPU wedge is
cleared and the host has a clean `MemAvailable` baseline. The quantizer is
CPU-only and the GPUs do not need to be healthy for it, but the result is
not testable while the GPUs are wedged.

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

Inspected under `/data/git`:

- `r9700-stack` — eight-R9700 GLM results and root-port/link notes.
  Transferable: link topology checks and the eight-card launch shape.
  Not transferable: its model-specific kernels and flags.
- `radiance` — multi-GPU scheduling and link probes.
  Transferable: guard and topology validation ideas.
- `Strata` — tiered storage and placement.
  Transferable: host/device tiering for cold tables.
- `llama.cpp` — GGUF quant formats and layer-offload scheduling.
  Not directly usable: hipfire refuses GGUF weights. Its `-sm` scheduling
  is a reference for host/device row placement, not a runtime dependency.
- `ROCmFPX` — gfx1201 probing and kernel experiments.
  Transferable: arch-specific validation and channel tests.

No external repo was built, no code was copied, and no performance claim
from those repos is repeated here.

## 12. Experiments after a clean boot

Stop at the first failed gate. Do not run the next case on a wedged GPU.

1. **Boot and reset.** Reboot with the recommended kernel line. Confirm
   `rocm-smi` reports 0% on all eight GPUs and no stale process.
2. **Small-context EP8 control.** 32k, one prompt, `--spec off`, 8 tokens.
   Measure load time and first-token time. If it wedges, capture the GPU
   use map and the kernel-log lines, then stop.
3. **Disable the gathered QSA WMMA gate.** Repeat the 32k control with
   `HIPFIRE_QWEN4_QSA_WMMA_GATHER=0`. If the first token appears, the
   gathered prefill kernel is the wedge and its gfx1201 path needs a
   separate fix; do not promote the fallback as the default.
4. **256k load.** 256k, one prompt, 8 tokens. Confirm the rank-7
   `loaded` line and first token. Do not run a second model while the
   first is resident.
5. **Isolate the collective.** Repeat 32k with
   `HIPFIRE_EP_PEER_ALLREDUCE=0` and with `1`; a difference names the
   peer-allreduce path as the wedge source. With `0`, RCCL removed one
   GPU from the wedge map but not the rank-local wedge.
6. **Concurrency.** 8 slots, one 256k prompt, then eight 256k prompts.
   Measure TTFT and decode separately. A 256k prefill is not a short
   prompt and must not be compared across different prompt bytes.
7. **Prefix sharing.** Same 256k prefix for eight sessions. Compare
   resident bytes and TTFT with and without sharing.
8. **Host swap.** Park four 256k sessions and resume them. Verify the
   host tier does not OOM and the disk tier does not refill the full
   context on every turn.
9. **Architecture variants.** Only after the AR path is stable:
   EP4 balanced, EP8 static, `HIPFIRE_QWEN4_TRUNK_TIER=mq6`. The
   architecture or prompt bytes must be recorded with every result.
10. **DeepSeek engram feasibility.** Not before an engram carrier exists.
   A host-mapped engram prototype can be measured on one GPU without the
   full model, but a full DeepSeek serve is blocked by the missing
   implementation.

Every timing claim needs a fresh process, interleaved arms, and the
prompt md5. No tok/s number in this file is a measurement.
