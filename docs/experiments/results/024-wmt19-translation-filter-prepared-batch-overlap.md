# WMT19 Translation Filter Prepared-Batch Overlap

## Scope

This experiment follows up
[result 023](023-wmt19-translation-filter-pipeline-overlap.md), which found
that reader and writer concurrency did not hide the model-v2 predicate's CPU
preprocessing. It tests one-batch look-ahead inside that predicate: prepare the
next batch on one bounded CPU thread while TensorFlow scores the current
prepared batch. It is a scheduling optimization, not a filter policy or model
change.

The benchmark artifact names call the baseline `legacy`, but it is not an old
revision: a thin wrapper hides the prepared protocol while invoking the same
final `ModelV2Quality.call_batch()` implementation synchronously. The comparison
therefore isolates scheduling rather than implementation-version differences.

The dependency boundary remains unchanged. AnyDataset owns the optional generic
prepared-batch protocol and filter execution pipeline. Workspace binds the
WMT19 model-v2 predicate and its Bicleaner scorer to that protocol. AnyDataset
does not depend on AnyTrain or Workspace.

## Implementation and Revisions

- AnyDataset `f9c12d8` adds `prepare_batch()` / `score_prepared()` and a
  single-future look-ahead path. The first preparation stays on the filter
  worker thread so model/runtime initialization is not moved to a background
  thread; subsequent preparation is bounded to one pending batch. Inference
  remains serial.
- Workspace `a45e1a7` splits `ModelV2Quality` at the hard-rule and Bicleaner
  tokenizer/model boundary while preserving selected-row mapping and final
  decision order.
- AnyDataset `1c967a5` releases failed prepared-inference exceptions, clears the
  CUDA cache before adaptive OOM fallback, fixes fallback timing statistics,
  and makes the CPU-only/thread-safe preparation contract explicit.
- Local AnyDataset verification at the final revision completed with `1452
  passed, 1 skipped, 332 subtests passed`; Ruff check and basedpyright also
  passed. The only full-tree Ruff format failure was the pre-existing modified
  `tests/test_translation_quality.py`, which this work did not change.

The remote checks used Fudan host 121, physical GPU0, an NVIDIA
A100-PCIE-40GB, Bicleaner AI 3.6, TensorFlow 2.20.0, Transformers 4.57.3, and
batch size 512. The checked-out revisions were Workspace `a45e1a7` and
AnyDataset `1c967a5`. Production filters remained on another physical GPU.
Artifacts are below
`/mnt/pami202/zhuyin/dynamic/debug/translation-filter-prepared-20260819/`; no
production cache or catalog was modified.

The fixture was extracted by `extract_translation_rows_remote.py` from ordered
indexes `0..1023` of the live Workspace `zh-en` train branch. Its `rows.json`
SHA-256 is
`c608ee4d548d25cc3384d44519bf5ee51ebbf425725e6cc77c6613f9ea84b9f0`.
`compare_bicleaner_paths_remote.py` ran the scorer equivalence gate.
`run_translation_filter_memory_remote.sh` invoked
`translation_filter_memory_benchmark.py` in the alternating order
`legacy-1, prepared-1, legacy-2, prepared-2, legacy-3, prepared-3`. The two
benchmark invocations differed only in these controls:

```bash
BENCH_NAME=memory-ab-a45e1a7-f9c12d8 BENCH_ROW_REPEATS=1 \
  bash run_translation_filter_memory_remote.sh
BENCH_NAME=memory-steady-ab-a45e1a7-f9c12d8 BENCH_ROW_REPEATS=8 \
  bash run_translation_filter_memory_remote.sh
```

## Correctness Gate

The real Bicleaner checkpoint scored the same 1,024 source rows through both
the existing synchronous `call_batch()` entry and the new
`prepare_batch()` + `score_prepared()` entries, in two batches of 512.

| Check | Result |
| --- | ---: |
| Compared scores | 1,024 |
| Bit-for-bit equal scores | 1,024 |
| Maximum absolute score difference | 0 |
| Label mismatches | 0 |
| Non-pad tokens | 60,937 |
| Padded tokens | 153,600 |

All six steady-state runs below also produced row-for-row identical decision
and metric Parquet data. Every run completed without OOM and returned `7,416`
accept and `776` review decisions. These are the 1,024-row counts (`927` accept
and `97` review) repeated eight times.

## Real-Store Smoke

One fresh-cache run per mode read the same first 1,024 committed rows from the
growing WMT19 `zh-en` translation store and exercised the complete Workspace
follower and AnyDataset publication path.

| Scheduling | Elapsed | Throughput | Decisions |
| --- | ---: | ---: | --- |
| Synchronous | 105.457 s | 9.710 samples/s | 927 accept, 97 review |
| Prepared look-ahead | 103.191 s | 9.923 samples/s | 927 accept, 97 review |

This is an end-to-end functionality smoke, not a throughput conclusion. Source
store/NFS waiting accounts for roughly 100 seconds of each single run, and the
2.1% observed wall-time difference has no repetition and cannot be attributed
to prepared look-ahead.

## Two-Batch Mechanism Smoke

An in-memory replay removed source-store waiting and used two batches of 512.
Each process warmed the scorer path on four rows before timing, and every run
used a fresh `ANYDATASET_HOME`.

| Scheduling | Raw elapsed times | Mean | Range |
| --- | --- | ---: | ---: |
| Synchronous | 4.2639 s, 4.2905 s, 4.4348 s | 4.3298 s | 4.2639--4.4348 s |
| Prepared look-ahead | 4.3683 s, 4.3151 s, 4.2995 s | 4.3276 s | 4.2995--4.3683 s |

Prepared runs waited only `0.020--0.039 ms` for the second prepared batch at
the batch boundary. This confirms that the single look-ahead completed in time,
but a two-batch run offers only one overlap opportunity and shows no measurable
wall-time improvement.

## Fixed-Content Steady-State Replay

The predicate-focused benchmark repeated the same 1,024 real source rows eight
times, yielding 8,192 rows and 16 batches per run. This is a fixed-content
synthetic replay, not 8,192 independent samples. It used `num_workers=0`,
`write_workers=0`, and one 8,192-row commit/shard. The run order alternated
synchronous and prepared modes, and each run used a new cache directory. A
four-row hot-model warmup preceded timing; it did not fully warm the batch-512
shape.

The table reports top-level `produce()` wall time. Token throughput uses the
same 487,496 non-pad tokens in every run.

| Pair | Scheduling | Elapsed | Samples/s | Non-pad tokens/s | Predicate | Prepare | Prepare wait |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Synchronous | 17.3077 s | 473.31 | 28,166 | 16.3989 s | - | - |
| 1 | Prepared | 16.7046 s | 490.40 | 29,183 | 15.3477 s | 5.1118 s | 0.0308 s |
| 2 | Synchronous | 17.2619 s | 474.57 | 28,241 | 16.3040 s | - | - |
| 2 | Prepared | 16.5181 s | 495.94 | 29,513 | 15.1553 s | 5.0198 s | 0.0103 s |
| 3 | Synchronous | 16.9590 s | 483.05 | 28,746 | 16.1117 s | - | - |
| 3 | Prepared | 16.6344 s | 492.47 | 29,307 | 15.2014 s | 5.1709 s | 0.0256 s |

| Scheduling | Mean elapsed | Median elapsed | Elapsed range | Aggregate samples/s | Aggregate non-pad tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synchronous | 17.1762 s | 17.2619 s | 16.9590--17.3077 s | 476.94 | 28,382 |
| Prepared look-ahead | 16.6190 s | 16.6344 s | 16.5181--16.7046 s | 492.93 | 29,334 |

Mean wall time fell by `3.24%`, and throughput increased by `3.35%`. The three
paired wall-time reductions were `3.49%`, `4.31%`, and `1.91%`, so every pair
moved in the same direction. Prepared runs averaged `5.1008 s` of CPU
preparation work but only `0.0222 s` of boundary waiting. Preparation time is
concurrent work and must not be added to wall time.

The maximum observed memory on physical GPU0 was `5,051 MiB`, with no OOM.
The 250 ms `nvidia-smi` telemetry observed intermittent utilization up to 100%,
but it is only qualitative evidence: it is too coarse to prove that CPU work
overlapped specific GPU kernels. The near-zero boundary wait only establishes
that next-batch preparation was ready when consumed at the following boundary;
combined with the submission order, this is consistent with preparation and the
current `score_prepared()` call overlapping.

`predicate_seconds` is intentionally not compared between modes. Synchronous
mode records preparation and scoring together, while prepared mode records only
`score_prepared()` there and reports CPU work separately as `prepare_seconds`.
The in-memory source also removes source/NFS I/O, and the single synchronous
writer is not the production writer configuration, so this benchmark isolates
the predicate more than the production end-to-end path.

## Conclusion

CPU preprocessing is now asynchronously scheduled one batch ahead without an
AnyDataset-to-AnyTrain dependency or concurrent model inference. Correctness is
unchanged for the tested checkpoint and rows. On the A100, the controlled
16-batch replay consistently improves effective throughput, averaging `3.35%`;
the observed benefit is modest because preparation was not on the critical path
at the measured batch boundaries.

Keep batch size 512 and `num_workers=0` for this WMT19 filter. The real-store
smoke proves that the Workspace follower runs through publication, but it does
not establish a production throughput gain while NFS/source waiting dominates.
Any stronger CPU-kernel overlap claim requires a TensorFlow profiler trace, and
production end-to-end speed should be reassessed only after source-store I/O is
controlled.
