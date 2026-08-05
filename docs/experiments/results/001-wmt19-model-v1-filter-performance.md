# WMT19 `model_v1` Filter Performance

## Scope

This result analyzes execution performance of the native WMT19 zh-en
`model_v1` filter. It does not change the filter policy or compare output
quality. The measured model stage runs after the lightweight default filter and
contains the pinned Chinese GEC and English acceptability predicates documented
in `docs/datasets/wmt19.md`.

The questions are:

1. How much end-to-end throughput is gained by increasing the predicate batch
   size from 384 to 512?
2. Is the model stage starved by dataset loading when `num_workers=0`?
3. Which execution settings are justified for the full train filtering run?

## Method

- Date: 2026-08-05.
- Host class: one RTX 4090 24 GB per run on Fudan host 144.
- Workspace revision: `9a999344f586b16dcd90e250a71c7918b68aa19c`.
- anydataset revision: `562573be3eb63789331562e4939dd51050d8051a`.
- Input: the same first 102,400 samples of the 19,820,495-sample lightweight
  `accept` partition.
- Isolation: each run has an independent model-filter cache and one independent
  GPU process. Source data and the completed lightweight cache are shared
  read-only.
- Common options: metrics disabled, `commit_samples=4096`, `write_workers=4`,
  `write_prefetch=8`, and one-second GPU telemetry.
- The final sweep sets Hugging Face, Transformers, and Datasets offline mode so
  repository revision checks cannot add network retry noise.
- Runs are compared at the exact progress point `scan=102400`; later writer
  completion is not used as the model-throughput boundary.
- GPU means below use samples after the assigned GPU has more than 5 GB
  allocated, excluding model-load idle time while retaining between-batch
  stalls. Peak VRAM covers the complete run.

This is an end-to-end filter benchmark. It includes dataset access, collation,
tokenization, both model predicates, result collection, and background fragment
writing. It is not a kernel-only GPU benchmark.

## Batch-size scaling

The offline simultaneous single-GPU comparison produced:

| Batch size | `num_workers` | Time at `scan=102400` | Scan rate | Mean SM utilization | Peak VRAM | Mean power | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 0 | 665 s | 164.9 sample/s | 45.8% | 22,367 MB | 196.3 W | 0 |
| 512 | 0 | 595 s | 185.7 sample/s | 54.7% | 23,860 MB | 210.9 W | 0 |

The observed throughput ratio is `185.7 / 164.9 = 1.126`, so batch 512 is
about 13% faster by scan rate. Its boundary-time ratio is `665 / 595 = 1.118`,
equivalent to 10.5% less elapsed time. The batch-size ratio
`512 / 384 = 1.333` is only the maximum
throughput gain under the unrealistic assumption that batch latency stays
constant. The implied average predicate-batch latency is:

- batch 384: `384 / 164.9 = 2.33 s`;
- batch 512: `512 / 185.7 = 2.76 s`.

Batch 512 processes 33% more samples per call, but each call takes about 18%
longer in the clean comparison. Therefore its expected throughput gain is
approximately `1.333 / 1.18 = 1.13`, matching the measurement. Extra model computation,
variable-length padding, and increasing memory/bandwidth pressure make scaling
sublinear. CPU, dataset, and writer work also cannot be reduced in direct
proportion to predicate batch size.

An earlier non-offline comparison measured 161.2 sample/s for batch 384 and
187.0 sample/s for batch 512, suggesting a 16% gain. It emitted Hugging Face
network retry warnings even though both runs used pinned local model data. The
offline 13% result above supersedes it for decisions; the earlier result remains
useful only as evidence that batch 512 consistently wins on the same window.

## Reader-worker sweep

The initial batch comparison did not tune `num_workers`: both runs used the
workspace default `num_workers=0` and `read_prefetch=None`. A controlled sweep
therefore compares batch 512 with `num_workers=0,2,4,8`; the batch-384 offline
control uses `num_workers=0`.

| Batch size | `num_workers` | Read prefetch | Time at `scan=102400` | Scan rate | Mean SM utilization | Peak VRAM | Mean power | OOM |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 0 | none | 665 s | 164.9 sample/s | 45.8% | 22,367 MB | 196.3 W | 0 |
| 512 | 0 | none | 595 s | 185.7 sample/s | 54.7% | 23,860 MB | 210.9 W | 0 |
| 512 | 2 | default (2) | 600 s | 184.3 sample/s | 54.5% | 23,860 MB | 206.6 W | 0 |
| 512 | 4 | default (2) | 599 s | 185.7 sample/s | 53.9% | 23,946 MB | 213.6 W | 0 |
| 512 | 8 | default (2) | 596 s | 185.9 sample/s | 56.7% | 23,860 MB | 222.1 W | 0 |

`num_workers` controls PyTorch DataLoader processes that fetch WMT19 samples.
It does not parallelize either GPU predicate. Increasing it can help only when
sample loading/collation cannot keep the predicate supplied. It can also add
process startup, IPC, memory, and cache contention, so larger values are not
assumed to be faster.

All batch-512 worker settings are within 0.9% by scan rate, and their boundary
times differ by only five seconds over roughly ten minutes. `num_workers=8`
raises mean utilization and power without producing a meaningful throughput
gain. The source cache can therefore supply the model stage synchronously;
reader loading is not the limiting stage on this setup.

## Conclusion

- Use `batch_size=512` on a clean 24 GB card. It is consistently faster than
  batch 384, with the clean controlled gain measured at about 12% to 13%, not
  the idealized 33% batch-size ratio.
- Keep `num_workers=0` and `read_prefetch=None`. Higher worker counts do not
  improve throughput and add processes, IPC, CPU work, and power draw.
- The remaining headroom is not in dataset reading. Further optimization should
  profile predicate tokenization/model time and length-aware batching before
  adding more loader or writer concurrency.
- All controlled runs completed the target window without an OOM. Batch 512 is
  nevertheless close to the card limit, so the full run must keep OOM split
  fallback and its counters enabled.

## anydataset Logging Audit

Before the instrumentation change, logging was sufficient for run health and
recovery, but not for a complete performance diagnosis.

The existing useful signals were:

- `run.json` records the anydataset version, command line, working directory,
  process ID, start time, and `ANYDATASET_HOME`.
- `events.jsonl` and `filter.log` record cache hit/miss context, cache identity,
  source sample count, resume coverage, and missing ranges.
- stdout progress reports scan count/rate, writer count/rate, current writer
  pending depth, and the most recent writer-job latency.
- When CUDA OOM occurs, anydataset records worker, predicate, failed batch size,
  binary retry sizes, cumulative `oom_count`, `predicate_calls`, and
  `split_call_ratio` as both visible progress and a structured warning event.
- Multi-device workers have per-rank lifecycle/error logs, which are useful for
  identifying a failed shard.

These signals answer whether a run started with the intended arguments, whether
it resumed the intended cache, whether scan or writer progress stopped, and
whether OOM fallback is firing too frequently. They were enough to operate the
full filter safely.

They did not explain the remaining throughput limit:

- Periodic scan/writer progress is not written as structured events. In this
  benchmark it survived only because the launcher redirected stdout to a
  separate `run.log` outside the anydataset log directory.
- `predicate_calls`, `oom_count`, and `split_call_ratio` are emitted only when an
  OOM happens. A zero-OOM run has no persisted final batch-call summary.
- There is no timing split for waiting on the DataLoader, predicate execution,
  result conversion, output-queue blocking, or writer backpressure.
- There is no distribution of effective batch sizes or predicate-call latency,
  so mean, p50, p95, and long-tail stalls cannot be compared between settings.
- There is no token/sequence-length or padding summary. It is therefore
  impossible to quantify how much variable-length padding explains sublinear
  batch scaling.
- anydataset sees the combined WMT19 predicate call and cannot distinguish time
  spent in Chinese GEC from English acceptability inference.
- GPU utilization, memory, and power are supplied by the workspace-side GPU
  monitor, not by anydataset. CPU, RSS, disk I/O, and DataLoader worker activity
  are also absent.
- Interrupted benchmark runs do not write a final aggregate summary. The
  structured event files for the batch-512 `num_workers=0` run contained only
  `filter_cache_miss` and `filter_resume`.

The audit resulted in the following generic anydataset additions:

1. A structured `filter_worker_summary` at worker exit now contains
   samples, predicate calls, requested/effective batch-size statistics, OOM
   splits, split/call ratio, predicate seconds, loader-wait seconds, and
   output-queue blocked seconds. Zero-OOM runs therefore persist final counters.
2. A structured `filter_run_summary` after workers and writers finish aggregates
   per-worker counters plus scan/writer wall time and backpressure time.
3. A throttled `filter_progress` event persists scan/writer counts and rates,
   writer pending depth, maximum pending depth, backpressure, and elapsed time.
   A final progress event is forced at run exit.
4. Keep predicate-specific substage timing optional. Generic predicate-call
   timing belongs in anydataset; GEC-versus-CoLA timing belongs in the WMT19
   model predicate because only that layer knows its internal stages.
5. Keep GPU telemetry outside the mandatory anydataset core, or expose a generic
   telemetry callback. Hard-coding `nvidia-smi` would make the dataset runtime
   unnecessarily NVIDIA- and location-specific.

With these counters, anydataset can now distinguish reader wait, generic
predicate cost, multi-device output-queue blocking, and writer backpressure.
Workspace GPU telemetry is still required for utilization, memory, and power;
WMT19-owned instrumentation is still required to separate GEC from CoLA and to
measure token lengths or padding directly.

## Decision rule

- Prefer the highest stable scan rate measured on the same sample window, not
  the largest batch or worker count.
- Treat batch 512 as a near-limit 24 GB setting because its observed peak is
  23.86 GB. Keep anydataset's CUDA OOM binary-split fallback enabled and monitor
  `oom_count`, `predicate_calls`, and `split_call_ratio` during the full run.
- Do not compare instantaneous rates from different resume offsets. WMT19 text
  lengths and padding cost vary by region, so different data windows can reverse
  a short snapshot comparison.
- Retain `num_workers=0`; the controlled worker sweep found no measurable
  throughput benefit from 2, 4, or 8 workers.
