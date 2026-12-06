### Features: 8× R9700 Flash-Next 256k serve template

- **Added: a serve profile, systemd user unit, and a GPU-wedge guard for
  eight R9700s.** The profile selects EP8 through
  `HIPFIRE_TOPOLOGY_EP=8`, a 256k window, the peer all-reduce transport,
  the non-gathered QSA route, and a 24,576-row prefill chunk (the
  long-context lever: 4.6× the 4,096-row default's prefill rate, 5.0×
  less latency for a near-256k prompt). It is one fixed slot: `serve`
  rejects multi-slot on EP8 (`requires pp=tp=1`), so there are no parked
  sessions and no prefix cache.
- **Measured: the short-prompt controls reach a first token.** The 32k
  peer path gives 3.20 tok/s and the 256k peer path gives 3.30 tok/s,
  about 1.8× and 1.9× the RCCL results. A near-256k prompt with 24,576-row
  chunks (213,491 tokens) prefills in 341.6 s (626.8 token/s) and returns
  16 thinking tokens at 22.4 token/s with no wedge; the 4,096-row route
  needed 1,706.9 s on a comparable prompt.
- **Changed: the wrapper and the env profile request
  `HIPFIRE_PREFILL_CHUNK_ROWS=24576`.** The attach falls back to a smaller
  rung by itself when a load cannot admit the larger chunk.
- **Changed: the unit requests `LimitMEMLOCK=infinity`.** The user
  manager clamps that to its inherited hard limit (8 MiB until
  `DefaultLimitMEMLOCK=infinity` lands in `/etc/systemd/system.conf.d/` and
  the manager restarts); on this host it now reports unlimited and the
  256k route reaches its first token at 345.7 s.
- The instance wrapper passes `--idle-timeout 0` from
  `HIPFIRE_IDLE_TIMEOUT`; without it the default 300 s eviction unloads
  the model between turns.
- **Added: a wedge guard.** It refuses to start when a GPU is busy after
  its owner exited, warns on unmeasured kernel parameters, and resets
  wedged cards when no serve process is alive. It matches a `daemon` child
  by executable path, so a stale child that holds VRAM at 0% use is not
  reported as idle.
- **Added: lock-directory creation in the instance wrapper.**
  `HIPFIRE_LOCK_DIR` defaults to `$XDG_RUNTIME_DIR/hipfire` and the
  wrapper creates it, because the tmpfs path is gone after every reboot
  and a unit start would otherwise fail on a missing lock directory.
- **Added: `attention.qsa_gather_pm` (`HIPFIRE_QSA_GATHER_PM`).**
  `false` runs the hipcc twin of the Qwen4 QSA gathered prefill kernel
  instead of the PeaceMaker builder image. The PM image is both the
  fastest decode route (`indexed_attention_gathered_wmma_f16_pm_gfx1201`)
  and the source of the R9700 EP8 GPU hang, so the twin is the servable
  choice on that route.
- **Removed: the R9700 kernel-cmdline helper.** External evidence says
  `amdgpu.mes_log_enable=1` already fixes the MES TLB timeout and does not
  help this host, so the helper wrote unmeasured boot parameters. The
  guard warns on those parameters instead of failing a start.
- **Measured: the DeepSeek V4.1 source is FP8, not BF16.** Its 48 shards
  carry routed experts as E4M3 + E8M0 `[32, 32]` blocks and two engram
  tables of ~189 GiB total, so the quantizer re-quantizes FP8 and the
  engram tables cannot be host-mapped on this host (116 GB available).
