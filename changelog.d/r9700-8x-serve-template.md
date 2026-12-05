### Features: 8× R9700 Flash-Next 256k serve template

- **Added: a serve profile, systemd user unit, and a GPU-wedge guard for
  eight R9700s.** The profile selects EP8, a 256k context, paged
  multi-slot KV, host and disk swap ceilings, and a 4,096-row prefill. The
  guard refuses to start when a GPU is busy after its owner exited, warns
  on unmeasured kernel parameters, and offers a reset path when no serve
  process is alive. The setup is a template: it has no measured first
  token yet, and GPU 2 is currently wedged at 100%.
- **Removed: the R9700 kernel-cmdline helper.** External evidence says
  `amdgpu.mes_log_enable=1` already fixes the MES TLB timeout and does not
  help this host, so the helper wrote unmeasured boot parameters. The
  guard warns on those parameters instead of failing a start.
