# WMT19 Live Selection Reader Performance

## Outcome

The filtered WMT19 Qwen-TTS producers were input-bound because generic map-style
batch reads were lost at several AnyDataset layers. Filtering was not short of
committed samples and did not require a dataset-specific branch: it remains an
optional logical-index projection over the same source universe. Fixed and live
open paths share the same read implementation; a live view only allows its
committed metadata prefix to advance.

After four generic fixes, subsequent four-pair reader batches fell from roughly
9-10.7 seconds to 0.05-0.06 seconds in both translation directions. The Qwen
provider remained about 0.7 pair/s, so production is now provider-bound.

## Diagnosis

Before the fix, both model-v2 accepted selections contained millions of visible
rows, yet the detached producers repeatedly waited for input. The observed
baseline was about 10.7 seconds per four-pair `en-zh` reader batch and about 9
seconds per four-pair `zh-en` batch. Provider batches took about 4-7 seconds,
GPU utilization frequently fell to zero, and the main process reported roughly
50 MB of reads over five-second samples while traversing shared catalog state.

Four independent costs accumulated:

1. `_LiveSelectionView.selected_index()` refreshed live length even for cached
   positive positions.
2. `DatasetUniverse.__getitems__()` repeatedly queried length within a batch.
3. `MapStyleSampleIndexDataset` did not expose `__getitems__`, so DataLoader
   adapted a logical batch back into scalar reads.
4. The single-device `num_workers=0` materializer used scalar missing-record
   reads before provider batching.

The first two affected live selection metadata traversal. The latter two lost
batching regardless of dataset or filter identity, which is why the final fix
belongs in AnyDataset rather than the WMT19 loader.

## Changes

| AnyDataset revision | Generic behavior |
| --- | --- |
| `aea974d` | Reuse the committed live-selection prefix for cached indexes. |
| `2b84c1f` | Avoid a live length refresh for positive indexes in a known batch. |
| `a77b595` | Preserve map-style `__getitems__` through the runtime DataLoader adapter. |
| `8c15fa0` | Batch missing-record reads in the direct single-device materializer path. |

The changes do not add a WMT19, filter-present, or live-only execution branch.
Selection still remaps visible positions to physical source indexes; the source
dataset then serves those indexes through the same scalar or batch protocol.

## Measurements

| Stage | zh-en reader, 4 pairs | en-zh reader, 4 pairs | Interpretation |
| --- | ---: | ---: | --- |
| Baseline | about 9 s | about 10.7 s | Repeated metadata and scalar reads dominate. |
| Cached selection prefix | about 3 s | about 3-5 s | Live metadata refresh cost is reduced. |
| Batched DataLoader path | 0.05 s | not applicable | Three-replica path is provider-bound. |
| Batched direct path | 0.05 s | 0.05-0.06 s | Single-device path is also provider-bound. |

The production observations used pair batch 4, 64-pair fragments, zero reader
workers, one writer, and writer prefetch 2. The `zh-en` process used three
independent RTX 4090 replicas; `en-zh` used one RTX 4090D. The device layouts
exercise different materializer paths and therefore cover both final batching
fixes.

After the final `en-zh` restart, the process resumed from durable row 832 and
committed row 896. Its reader reported 0.05-0.06 seconds for all steady batches
after the first cold payload; provider throughput remained 0.7-0.8 pair/s. The
active `zh-en` process, which already contained the DataLoader batching fix,
advanced from row 7,508 to at least row 8,806 with 0.05-second reader batches and
about 0.7 pair/s provider throughput.

## I/O Counter Limit

A ten-second sample of the final `en-zh` parent process increased `rchar` by
65,207,708 bytes, `read_bytes` by 2,813,952 bytes, and `syscr` by 480 calls.
The parent also exchanges model inputs and generated payloads with two vLLM-Omni
stage processes, so `rchar` is not a catalog-only NFS metric. The decisive
evidence is that reader latency dropped below provider latency and stayed there;
the counter sample does not support claiming that all parent-process reads
disappeared.

## Validation

The final AnyDataset revision passed 1,264 tests, one skip, 327 subtests, Ruff,
and BasedPyright. The shared Fudan checkout was advanced to `8c15fa0` before the
final single-device restart. Both production processes crossed a durable
fragment boundary after their applicable fix, and neither reported an OOM or
writer backlog.

The current detached process groups at measurement time were `1383582` for
`zh-en` and `1413456` for `en-zh`. Runtime logs and generated stores remain
outside Git.
