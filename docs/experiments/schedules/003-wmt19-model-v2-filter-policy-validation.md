# WMT19 `model_v2` Filter Policy Validation

## Objective

Build and validate a high-recall native WMT19 zh-en filter that evaluates raw
WMT19 pairs with a bilingual model instead of irreversibly discarding the
default lightweight filter's number and formatting findings.

The validation must answer four questions before a full-train cache is built:

1. Does the policy preserve obvious hard failures while recovering aligned
   pairs rejected by monolingual or surface-form rules?
2. Are the Bicleaner score boundaries stable across batch execution and
   supported by human inspection?
3. Do the `accept`, `review`, and `reject` partitions have useful operational
   meanings on real samples?
4. Can the filter sustain a 24 GB single-GPU production setting with observable
   OOM fallback, predicate, loader, writer, and GPU counters?

## Policy under test

- Start from raw WMT19 `train`, not the default-filter `accept` partition.
- Pin `bitextor/bicleaner-ai-full-en-zh` revision
  `7bed823cb30402e331d3d653b3898bbc1b38a386` and call it in its declared
  English-to-Chinese direction.
- Use nominal score boundaries `accept >= 0.45` and `reject < 0.2`; route both
  boundaries' `±0.001` margins to `review`.
- Keep invalid/empty text, language mismatch, long repeated runs, extreme
  length ratios, HTML mismatch, and strict placeholder mismatch as hard
  rejects.
- Normalize only audited cross-lingual numeric values (scaled units, range
  atoms, numeric century/decades, and explicit month names); route every
  unresolved exact-multiset mismatch to `review`.
- Explicitly route Unicode replacement characters and stripped exact source /
  target matches to `review` after sample audits show that the shared generic
  checks do not catch these WMT table/text cases.

## Validation protocol

- Run deterministic `train[:100000]` probes with metrics and 32 reservoir
  samples per label.
- Compare the original `0.6` boundary with the proposed `0.45` boundary, then
  repeat the same probe after every deterministic-policy fix.
- Manually inspect the final reservoir samples: up to 32 per label (the reject
  population may be smaller).
- Independently sample 12 final accepts from each score band `0.451-0.50`,
  `0.50-0.55`, and `0.55-0.60`.
- Use one clean RTX 4090, `batch_size=512`, `num_workers=0`, one writer, and
  one-second GPU telemetry for the final performance window.
- Require a completed `filter_run_summary`, zero unexplained OOM splits, no
  writer backpressure, and a published immutable generation.
- Diff the final numeric generation against the pre-equivalence generation,
  audit recovered shapes and every newly introduced review, and measure the
  numeric state-construction cost separately from the end-to-end GPU window.

## Decision boundary

This schedule validates a 100k policy probe. It does not publish or promote a
full-train cache. Full-train materialization requires the validation result,
code push, a non-ephemeral runtime with the model-v2 optional dependencies, and
a destination free-space check.
