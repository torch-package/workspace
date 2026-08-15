# AnyDataset Batched Stable Identity

## Outcome

The remaining filtered-live Qwen speech slowdown was caused by stable sample
identity being resolved one row at a time after each provider batch. AnyDataset
now exposes an optional batched identity protocol and uses it through the same
map-style path for fixed and live datasets, with or without a selection.

The production fix is AnyDataset revision `28fd755`. It has no WMT19 branch and
does not change the physical store layout. A selection only remaps logical
indexes; fixed and live readers use the same identity implementation, while the
live reader alone permits committed metadata to grow.

After deploying the revision and resuming the existing stores, one RTX 4090D
advanced at `0.698 pair/s` durable wall throughput instead of about `0.39
pair/s`. Three RTX 4090 replicas advanced at `2.26 pair/s` instead of about
`1.2 pair/s`. Both paths are now at the measured Qwen provider capacity.

## Generic Contract

- `BatchSampleIdentity.sample_ids(indexes)` is an optional public protocol.
- Existing datasets that only implement `sample_id(index)` retain a scalar
  fallback.
- `DatasetUniverse`, fixed/live selections, translations, segmented datasets,
  store readers, and map-style wrappers preserve the batch request.
- Segmented datasets group identity reads by immutable physical segment, then
  restore caller order and duplicate positions.
- Store rows are read in row-group-friendly sorted order and restored to caller
  order.
- The materializer removes completed and duplicate outputs before resolving
  all remaining identities once per accepted batch.

The runtime checks whether `sample_ids` is callable rather than relying on a
runtime protocol check because some existing datasets have a tuple attribute
with that name.

## Production Measurement

Both jobs used pair batch 4, 64-pair fragments, zero reader workers, one writer,
and writer prefetch 2. The shared Workspace checkout was `5ff3633`; the shared
AnyDataset checkout was `28fd755`.

| Branch | Devices | Resume row | Durable window | Durable pair/s | Provider wall pair/s |
| --- | ---: | ---: | --- | ---: | ---: |
| zh-en | 3x RTX 4090 | 15,450 | 946 pairs / 419 s | 2.26 | 2.27 aggregate |
| en-zh | 1x RTX 4090D | 2,944 | 256 pairs / 367 s | 0.698 | about 0.69 |

The `zh-en` window starts after all three workers had committed their first
post-restart shard: writer count 66 at elapsed 254 seconds through writer count
1,012 at elapsed 673 seconds. Provider count advanced from 96 to 1,048 in the
same window.

The `en-zh` window uses two durable boundaries: writer count 64 at elapsed 245
seconds through writer count 320 at elapsed 612 seconds. Across the surrounding
hot interval, provider count advanced from 76 at elapsed 245 seconds to 364 at
elapsed 660 seconds, or `0.694 pair/s`.

The progress rate that includes cold metadata and vLLM initialization remains
temporarily lower and is not a steady-state throughput measure.

## Read-Only Identity Probe

A separate process opened the same `en-zh` filtered live input and performed no
provider or writer work:

| Operation | Result |
| --- | ---: |
| Cold filtered-live open | 79.130 s |
| Four payload rows | 80.449 ms |
| Four stable IDs, one batch | 0.101 ms |

The four IDs were distinct. The previous scalar probe spent about 4.1 seconds
resolving four IDs, so the batched call removes more than four orders of
magnitude from this boundary. The read-only probe completed against the shared
source cache without creating or modifying a source lock.

`identity_*` and `postprocess_*` counters are included in worker and run
summaries. The production workers remain active, so their final postprocess
summaries have intentionally not been forced by another restart. The matched
provider and durable wall rates show that postprocess is no longer introducing
the former per-batch gap.

## Validation

The AnyDataset release gate passed with 1,272 tests, one skip, 327 subtests,
Ruff check and format, zero BasedPyright errors or warnings, 91.26% public type
completeness, package build/Twine checks, and an isolated wheel install. The
targeted identity/materializer suite passed 141 tests, one skip, and four
subtests.

The restarted production process groups were `2811145` for `zh-en` and
`2290705` for `en-zh` at measurement time. Both crossed multiple durable
fragment boundaries without an OOM or writer backlog and remain running.
