### Added

- DFlash 2 drafter support on the admitted single-device route for
  Qwen3.8-Flash-Next: the HF DFlash 2 draft (`incoai/Qwen3.8-Flash-Next-DFlash2`)
  converts with `dflash_convert --mq4v2` to a 483.87 MiB HFQ artifact and
  `hipfire run --spec dflash --model-draft <dflash2.mq4v2.hfq>` drafts with
  it on one gfx1201 card: 24k prompt, 160 tokens, tau 3.08 and 29.4 tok/s
  against the native MTP head's tau 4.13 and 35.1 tok/s. `dflash_block`
  controls the proposal width (4-16, `auto`).

### Fixed

- Serve profiles exported with `VAR=value` lines now reach the daemon:
  `hipfire-serve-instance.sh` sources a profile with `set -a`, so
  `HIPFIRE_DFLASH_DRAFT` and the other profile keys are real env vars
  rather than shell-local variables.

### Known issues

- Expert parallelism refuses DFlash by policy (`qwen4_ep_option_refusal`), so
  the EP8 route still needs a replicated per-rank DFlash drafter.
- `--spec off` on one gfx1201 card fails in the retained (Redline)
  replay with a GPU memory fault (HIP error 700) after the 24k prefill.
