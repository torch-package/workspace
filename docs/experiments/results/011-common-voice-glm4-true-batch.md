# Common Voice GLM4 True-Batch Efficiency

## Outcome

The previous fixed-order sweep omitted the existing `costs` path and therefore
overstated padding at larger batches. With effective GLM4 token lengths passed
to the AnyDataset planner, the measured throughput cap on one otherwise idle
Fudan `145` RTX 4090 D is:

```text
batch_size=32                 # maximum, not a fixed realized batch
max_batch_memory=1000000     # deliberately non-binding in this cap sweep
num_workers=8
prefetch_factor=2
write_workers=1
HF_HUB_OFFLINE=1             # only after pinned assets are complete
```

Cap 32 is the provider/model throughput point. Across three identical
1,024-row runs it averaged `104.59 sample/s` at the provider boundary and
`60.20 sample/s` end to end. The model averaged `8,376` valid token/s. Cap 16
averaged `100.66`, `59.18`, and `8,098` respectively, so cap 32 improved the
provider by 3.9% and wall throughput by 1.7%, while increasing observed device
memory from 2,669 to 3,405 MiB.

Use cap 16 when minimizing memory or padding matters more than the last few
percent of throughput. Do not raise the cap beyond 32 for this distribution:
cap 64 and 128 reduced provider throughput to `94.54` and `89.83 sample/s`,
while device memory rose to 4,903 and 6,603 MiB.

The implementation is a real batch path. Each planner batch produced exactly
one `GLM4Tokenizer.encode_padded()` call. The cap-32 run formed 35 actual
batches: 26 of size 32 and nine tail/constraint batches of size 2-30. The
realized mean was 29.26, not a hidden fixed or scalar loop.

## Cost-Aware Sweep

Every point processed the same first 1,024 rows and reopened an isolated store.
The planner used exact per-row valid GLM4 token lengths, its default 256-row
planning window and 20% padding limit. `max_batch_memory` was intentionally
non-binding so this experiment isolates the `batch_size` cap. The current
materializer delegates with `cost_aggregation="sum"`; this sweep does not claim
that its budget is a padded-memory bound.

| Cap | Calls | Actual batch min/mean/max | Provider sample/s | Wall sample/s | Model valid token/s | Token padding | `nvidia-smi` peak | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 130 | 5 / 7.88 / 8 | 94.00 | 55.95 | 7,691 | 12.9% | 2,461 MiB | 0 |
| 16 | 66 | 2 / 15.52 / 16 | 101.75 | 60.51 | 8,175 | 15.5% | 2,669 MiB | 0 |
| 32 | 35 | 2 / 29.26 / 32 | 104.88 | 60.23 | 8,406 | 16.7% | 3,405 MiB | 0 |
| 64 | 20 | 1 / 51.20 / 64 | 94.54 | 55.32 | 7,569 | 19.0% | 4,903 MiB | 0 |
| 128 | 12 | 6 / 85.33 / 128 | 89.83 | 54.75 | 7,203 | 20.1% | 6,603 MiB | 0 |

The valid workload was invariant: every run produced and read back exactly
`78,190` tokens with lengths 20-140. Token padding counts the actual model
output shape, including its padded tail; valid token throughput excludes that
tail. The 20.1% cap-128 aggregate can therefore slightly exceed the planner's
20% cost limit.

The regression beyond 32 remains after length grouping. Model time for the
same valid workload was 9.30 seconds at cap 32, 10.33 at cap 64 and 10.85 at
cap 128. Even padded-token processing rate fell beyond 32, so this is not only
more padding: the backend/kernel combination is less efficient at those larger
batch shapes. Loader service also declined from `327.8` to `298.5 sample/s`
between cap 32 and 128, but provider/model time remains the primary regression.

## Repeats

Cap 16 and 32 were repeated three times because their first wall measurements
were within 0.5%.

| Cap | Provider mean (range) | Wall mean (range) | Model valid token/s mean (range) | Token padding |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 100.66 (100.00-101.75) | 59.18 (57.57-60.51) | 8,098 (8,057-8,175) | 15.5% |
| 32 | 104.59 (104.26-104.88) | 60.20 (59.69-60.66) | 8,376 (8,345-8,406) | 16.7% |

The repeated provider result is stable and favors cap 32. Wall time contains
model setup, loader wait, writer work and segment publication, so its smaller
1.7% gain is the production-relevant expectation. A naive full-corpus
extrapolation at `60.20 sample/s` is about 5.4 hours on one 4090 D; it excludes
cache cold starts, failures and distribution drift outside this prefix.

## Cost Source

The `costs` capability already existed; omitting `--costs-file` and
`--max-batch-memory` from the earlier sweep was a benchmark error. For this
controlled correction, the 1,024 exact valid lengths were exported from the
previously verified GLM4 store and bound back to raw rows by source path through
a callable cost. Only selected prefix rows were queried; no fake suffix costs
were added for the remaining 1,176,147 samples.

The same values can be conservatively estimated before tokenization from audio
headers and the current GLM4 source contract:

```text
ceil(ceil(source_frames * 16000 / source_rate) / 1280)
```

On this prefix the header estimate matched 917/1,024 exact costs and
overestimated each of the remaining 107 by exactly one token (`78,297` versus
`78,190` total). That makes it suitable as a conservative production sidecar,
but the current `scripts.common_voice.bicodec_costs` workflow is still named
and formulated for BiCodec; a full GLM4 sidecar was not generated by this
benchmark.

## Main-Branch Boundary

The corrected sweep used clean merged main revisions:

- Workspace `25f50cc3`;
- AnyDataset `17fb3b91`;
- AnyTrain `41cdbe73`;
- GLM-4-Voice source `eb00ce9142e8d98b0ed7c57cd47e0d6d5dce9a1a`;
- weights `zai-org/glm-4-voice-tokenizer` revision
  `a5f2404e63c84e92f5238908e1706316324ebafa`.

There is one explicit cross-main compatibility adapter in the instrumented
runner. Workspace main still passes `commit_samples`, while AnyDataset main
renamed the materializer field to `fragment_samples`; the adapter drops the
unset value or maps a set value before constructing the current materializer.
It does not alter batching, costs, provider calls or output values. The GLM4
descriptor was also registered in-process because its Workspace registry
change is not yet merged.

The runtime was `py312-cu124-bicodec-glm4-debug` with Python 3.12.13, Torch
2.5.1+cu124 and Transformers 4.44.1. Outputs were isolated debug stores; no
canonical Common Voice root was written.

## No-Cost Baseline

The earlier fixed-order 1,024-row sweep remains useful only as a no-cost
baseline. It used AnyDataset `26ce928` and Workspace `4486263`, so end-to-end
rates are directional rather than a strict A/B against the current segmented
materializer.

| Fixed batch | Calls | Provider sample/s | Wall sample/s | Model valid token/s | Token padding | `nvidia-smi` peak | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 128 | 78.18 | 49.95 | 6,381 | 29.6% | 2,767 MiB | 0 |
| 16 | 64 | 80.25 | 52.70 | 6,434 | 34.8% | 3,663 MiB | 0 |
| 32 | 32 | 77.70 | 48.92 | 6,234 | 38.6% | 5,379 MiB | 0 |
| 64 | 16 | 67.53 | 45.76 | 5,443 | 40.8% | 7,487 MiB | 0 |

This baseline explains the original observation: increasing a fixed unordered
batch made padding grow faster than launch amortization helped. Costs move the
turning point from 16 to 32 and reduce cap-32 padding from 38.6% to 16.7%, but
they do not make arbitrarily large batches efficient.

## Evidence

- benchmark root:
  `$DYNAMIC_HOME/debug/common-voice-glm4-true-batch-20260810`;
- exact prefix costs: `reports/prefix-costs-1024.json`;
- corrected reports: `reports/cost-aware-cap{8,16,32,64,128}-1024.json`;
- cap-16/32 repeats: `reports/cost-aware-cap{16,32}-1024-r{2,3}.json`;
- corrected structured events: `$ANYDATASET_HOME/logs/20260810-055817-4100873`
  through `20260810-060302-4115836`;
- device telemetry: `reports/telemetry/gpu_cost-aware-cap*.csv`;
- corrected stores: `stores/cost-aware-cap*-1024*`;
- no-cost reports: `reports/batch{8,16,32,64}-1024.json`.
