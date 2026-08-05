# WMT19 `model_v1` Filter Sample Audit

## Objective

Audit actual WMT19 zh-en pairs from the published `model_v1` `accept`,
`reject`, and `review` partitions. The audit should determine what each label
means in practice, identify systematic false acceptance or rejection modes,
and provide evidence for a later filter-policy revision without changing the
published cache during the audit.

## Method

- Read generation `817bfaa8685f4648947bec68df2e1e6e` from the canonical
  anydataset filter cache.
- Uniformly sample 256 rows per label with seed `20260805`.
- Re-run the pinned Chinese GEC and English CoLA predicates in batches of 128
  to recover metrics that were omitted by the production `--no-metrics` run.
- Check cached-label reproducibility, joint rule labels, GEC edit ratios, CoLA
  scores, text lengths, and tokenizer lengths.
- Draw an independent blind sample of 24 rows per label with seed `20260806`
  for qualitative inspection of translation usability, fragments/headings,
  model corruption, and semantic mismatch.

## Decision boundary

This audit records evidence only. Changes to the public loader label set,
thresholds, model choice, or filter cache identity require a separate policy
decision and a new immutable filter revision.
