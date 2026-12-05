### Features: 8× R9700 Flash-Next 256k serve template

- **Added: a serve profile, systemd user unit, and a fail-closed GPU-wedge
  guard for eight R9700s.** The profile selects EP8, a 256k context, paged
  multi-slot KV, host and disk swap ceilings, and a 4,096-row prefill. The
  guard refuses to start on a busy GPU or an unsafe MES window, and a reset
  path is available when no serve process is alive. The setup is a template:
  it has no measured first token yet.
