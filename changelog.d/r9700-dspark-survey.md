### Added

- DSpark drafter survey: a DSpark draft for Qwen3.8-Flash-Next exists
  (shadowpa0327/Qwen3.8-Flash-Next-DSpark, block 7, target layers
  1/12/23/34/45, markov rank 256, confidence head) and converts with
  `dflash_convert --mq4v2`, but Qwen4 has no DSpark loader, so the
  converted artifact is refused as a legacy DFlash draft with no candidate
  selector. DSpark needs a new loader and selector next to the DFlash 2 one.
