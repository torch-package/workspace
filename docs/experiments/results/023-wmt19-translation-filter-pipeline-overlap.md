# WMT19 Translation Filter Pipeline Overlap

## Scope

This probe checks whether the workspace follower's reader prefetch and writer
concurrency produce measurable CPU/GPU overlap for the model-v2 translation
filter. It is a pipeline benchmark, not a quality or policy change.

## Method

- Date: 2026-08-19.
- Host: Fudan 121, physical GPU0, NVIDIA A100-PCIE-40GB. The existing
  production filters remained on the separate physical GPU1.
- Workspace revision: `3e03cefe805294384a7c7e6fe3cdd53328edd25f`.
- AnyDataset revision: `d673d32fc8c4612fd927e7b0f6843b8715c2848c`.
- AnyTrain revision: `15967b69f58a5e4441e9905ee682b6d289d4470f`.
- Source: the same first 1,024 committed rows of the growing `zh-en`
  translation branch (source status was `7,181,155` rows before the probe).
- Isolation: every setting used an independent decision cache below
  `/mnt/pami202/zhuyin/dynamic/debug/workspace-translation-filter-pipeline-benchmark-3e03cef`; no production cache or catalog was modified.
- All runs used `commit_samples=1024`, `max_shard_samples=1024`, offline
  Hugging Face mode, one GPU, and a fixed source window. A 1,024-row warmup
  preceded the measured runs.
- Telemetry: one-second `nvidia-smi` samples were written to
  `/mnt/pami202/zhuyin/dynamic/debug/workspace-translation-filter-pipeline-benchmark-3e03cef/telemetry/gpu0.csv`.

## Results

| Batch | Reader workers | Writer | Elapsed | Throughput | Predicate time | Loader wait | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0 | 1 + prefetch 2 | 28.544 s | 35.874 samples/s | 28.079 s | 0.312 s | 0 |
| 512 | 0 | 1 + prefetch 2 | 28.180 s | 36.338 samples/s | 27.772 s | 0.265 s | 0 |
| 512 | 1 | 1 + prefetch 2 | 30.316 s | 33.778 samples/s | 27.359 s | 2.402 s | 0 |
| 512 | 2 | 1 + prefetch 2 | 30.583 s | 33.483 samples/s | 27.683 s | 2.245 s | 0 |
| 512 | 0 | synchronous | 26.718 s | 38.326 samples/s | 26.298 s | 0.263 s | 0 |
| 512 | 0 | 1 + prefetch 2 (repeat) | 27.891 s | 36.715 samples/s | 27.488 s | 0.267 s | 0 |

The batch-512 asynchronous-writer baseline is only `1.3%` faster than
batch 256 (`36.338 / 35.874`). The two batch-512 asynchronous-writer runs
average `36.53 samples/s`; the synchronous-writer run is within the observed
single-window variance because writing itself took only `0.05 s` and reported
zero backpressure. It is not evidence that disabling the writer is a
production optimization.

Reader workers are counterproductive on this source and runtime: one worker is
`7.0%` slower than the zero-worker baseline and two workers are `7.9%` slower.
The worker processes increase loader wait from about `0.27 s` to `2.2--2.4 s`;
they do not reduce predicate time.

The GPU samples show short bursts rather than a continuously supplied device:
the one-second telemetry is mostly `0%` utilization while the Bicleaner
predicate runs, with transient peaks varying by window. This is consistent with
the predicate's internal CPU/tokenization and TensorFlow scheduling cost, not
DataLoader starvation. The measured loader wait is below 1% of wall time for
`num_workers=0`.

## Conclusion

The new follower provides task lifecycle overlap, but this experiment does not
show useful fine-grained CPU-reader/GPU-predicate overlap. Keep the production
filter at `num_workers=0`, `prefetch_factor=None`, and the existing batch 512
setting on A100. The next optimization target is inside `BicleanerAIScorer`
(CPU preprocessing and TensorFlow inference scheduling), followed by a
multi-process replica test if more GPUs are available. Do not increase reader
workers or claim a follower throughput speedup from this change.

The probe does not measure simultaneous translation materialization and
filtering on separate stages: the source was already committed and was read
as a growing branch. That cross-stage deployment remains an orchestration
capability rather than a measured throughput result.
