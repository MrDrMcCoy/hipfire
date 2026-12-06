### Fixed

- **A Qwen4 plain-AR load no longer takes the automatic retained (Redline)
  default.** On gfx1201 the Flash-Next MQ4-XTS base plus Q8 PLE rows recorded
  its one-row decode body (967 dispatches, 973 captured launches) and the
  first replayed packet never completed: `HIPFIRE_REDLINE_QUEUE_TIMEOUT` with
  `read_index=0 write_index=1`, then `GPU memory fault (HIP error 700)` from
  the following `hipMemsetAsync`. The same load answers every prompt under
  `HIPFIRE_REPLAY_BACKEND=hip`, with the gathered QSA PeaceMaker image on and
  off and at QSA fp8 and QSA q8 K/V, so the tape is the difference and the
  failure is a hard fault rather than a slow route. `retained_redline_default`
  cannot see which Qwen4 profile a load is, so the cell is fail-closed for
  every Qwen4 AR load; `replay.backend = "redline"` still selects the tape
  explicitly, which keeps upstream's 35B-A3B 72.55 -> 109.76 tok/s receipt
  available to an operator who wants it.
