### Features: 8× R9700 Flash-Next 256k serve template

- **Added: a serve profile, systemd user unit, and a GPU-wedge guard for
  eight R9700s.** The profile selects EP8 through
  `HIPFIRE_TOPOLOGY_EP=8`, a 256k window, the peer all-reduce transport,
  the non-gathered QSA route, and a 4,096-row prefill. It is one fixed
  slot: `serve` rejects multi-slot on EP8 (`requires pp=tp=1`), so there
  are no parked sessions and no prefix cache.
- **Measured: the short-prompt controls reach a first token.** The 32k
  peer path gives 3.20 tok/s and the 256k peer path gives 3.30 tok/s,
  about 1.8× and 1.9× the RCCL results. A near-256k prompt (219,469
  tokens) stalls after prefill and wedges GPUs 0/1; `rocm-smi -d 0/1
  --gpureset` recovers them. Full-context throughput remains open.
- The instance wrapper passes `--idle-timeout 0` from
  `HIPFIRE_IDLE_TIMEOUT`; without it the default 300 s eviction unloads
  the model between turns.
- **Added: a wedge guard.** It refuses to start when a GPU is busy after
  its owner exited, warns on unmeasured kernel parameters, and resets
  wedged cards when no serve process is alive. It matches a `daemon` child
  by executable path, so a stale child that holds VRAM at 0% use is not
  reported as idle.
- **Removed: the R9700 kernel-cmdline helper.** External evidence says
  `amdgpu.mes_log_enable=1` already fixes the MES TLB timeout and does not
  help this host, so the helper wrote unmeasured boot parameters. The
  guard warns on those parameters instead of failing a start.
