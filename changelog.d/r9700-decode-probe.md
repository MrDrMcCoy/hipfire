### Added

- `benchmarks/clients/decode_probe.py`: a served decode probe that reports
  prompt md5, prompt tokens, time to first content token and the content decode
  rate for one request, so a serve A/B carries its prompt bytes with every
  number.
