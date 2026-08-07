# WMT19 Dynamic MOSS/LongCat View Performance

## Outcome

The source-owned chain completed its full online, asynchronous drain, explicit
publication, and ready-read lifecycle on Fudan:

```python
WMT19(split="train[:4]").synthesize("moss").tokenize("longcat")
```

Both physical views started at `completed=0`, then reached
`completed=expected=4`, `pending=0`, and `finalized=true`. The waveform sample
contained aligned source and target waveforms. The token sample contained native
LongCat `semantic`/`acoustic` mappings for both roles. A separate ready-only run
opened both canonical stores without loading either provider.

The primary run used:

- host/GPU: Fudan `121`, GPU 3, NVIDIA A100-PCIE-40GB;
- runtime: shared `py312-cu129-moss-tts`;
- workspace: `6fafa293ea522207fa8ebcd02fcd2b348bfc60df`;
- anydataset: `4ce9bb6fcc85eea41fac03e2a3f520edd5f059ae`;
- anytrain: `83fd282ba3541cd65709e4716226f9b66f63d1dd`;
- split/batches: `train[:4]`, MOSS `1`, LongCat `2`;
- writer: `commit_samples=4`, `write_workers=1`;
- run root: `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/20260807T021424Z-a100`;
- summary SHA-256: `f2e8ac8c5d7c8e3b069cfc6ea9e3afc1996eb910f2ff4f92e6d326c5107ede76`;
- total fresh wall time: 332.11 seconds.

The later removal of the legacy public prepared-store module only privatizes an
archival adapter. It does not change `WMT19`, MOSS synthesis, tokenization, or
the measured hot path.

This four-pair run is a real-provider lifecycle and latency probe. It is too
small, and the GPU was too heavily contested, to be a stable production
throughput estimate.

## Online and publication

| Stage | Preflight | Open | Transform | First sample | Close drain | Finalize | Transform rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired MOSS waveform | 77.19 s | 119.15 s | 101.27 s | 20.51 s | 80.75 s | 2.16 s | 0.0395 pair/s; 0.0790 waveform/s |
| LongCat, two audio roles | 9 ms | 19.16 s | 5.03 s | 4.26 s | 0.77 s | 0.95 s | 0.7950 pair/s; 1.5901 role-output/s |

MOSS source/model opening plus generation dominates the run. Canonical
publication is small by comparison. The first requested item returns before the
full universe is complete; `close()` then drains the remaining work, while
`finalize()` publishes the already-complete staging fragments.

The canonical stores contained:

| View | Files | Bytes |
| --- | ---: | ---: |
| Waveform | 20 | 8,778,705 |
| LongCat | 20 | 115,669 |

The first LongCat sample used the AnyTrain-native mapping contract. Source
semantic/acoustic shapes were `[36, 1]` and `[36, 3]`; target shapes were
`[58, 1]` and `[58, 3]`.

## Ready-store access

The fresh four-pair run repeated each access pattern 100 times:

| View | Open | Cold scalar | Sequential | Random | Reordered/duplicate batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Waveform | 9.99 ms | 37.91 ms | 519.9 sample/s | 516.9 sample/s | 709.0 sample/s |
| LongCat | 7.85 ms | 28.14 ms | 947.0 sample/s | 949.7 sample/s | 1,270.0 sample/s |

A separate ready-only run over a two-pair canonical store repeated each pattern
1,000 times and confirmed the same order of magnitude:

| View | Status | Open | Cold scalar | Sequential | Random | Reordered/duplicate batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Waveform | 24.5 ms | 9.83 ms | 65.0 ms | 527.7 sample/s | 550.2 sample/s | 1,068.5 sample/s |
| LongCat | 16.8 ms | 6.93 ms | 23.9 ms | 934.0 sample/s | 939.7 sample/s | 1,447.3 sample/s |

That supporting run is
`$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/20260807T020303Z-a100`.
Its `summary.json` SHA-256 is
`5659a0c7ba626cbfc4e94b0ac015fc7ae51d0ac1eb2399c6ac3f5eac7d7d3d6f`;
its `ready_1000.json` SHA-256 is
`759035dadb092ea286b029a448beeab6baed4bc1e0ed098d099c8bc2c6a467aa`.

These tiny working sets benefit from cache and cannot establish large-store
random-access scaling. They do show that the canonical ready path works,
batched `__getitems__` is faster than scalar access, and store reads are not the
bottleneck in this generation probe. The result does not justify moving payloads
to Arrow; that decision still needs a representative large-store benchmark.

## GPU boundary

The primary probe process peaked at 24,734 MiB. During the LongCat window it
retained the MOSS backend, so the approximately 24 GiB resident process is not
the incremental memory cost of LongCat alone.

GPU 3 already had four unrelated `pymarl2` processes using about 7,096 MiB and
reported 97% SM utilization before launch. Device-level telemetry therefore
includes strong contention:

| Window | Device memory peak | Device SM mean/max | Power mean/max |
| --- | ---: | ---: | ---: |
| Waveform | 31,833 MiB | 97.46% / 100% | 93.52 W / 216.00 W |
| LongCat | 31,333 MiB | 96.00% / 100% | 76.25 W / 79.37 W |

Only the probe-process memory peak is attributable to this task. Total
utilization and power are retained as the observed contention envelope and must
not be reported as provider efficiency. Contention also makes transform
throughput unsuitable for capacity planning. A clean-GPU, larger-split run is
required before tuning batches or claiming production throughput.

## Shared-filesystem cleanup

The first probe on AnyDataset `6edfc5c` published both canonical stores, then
raised `ENOTEMPTY` while deleting custom staging directories. Writer close and
canonical commit had already completed. The custom staging branch was bypassing
the retry/quarantine contract used by default resume directories.

AnyDataset `4ce9bb6` routes custom staging cleanup through the same bounded
`ENOTEMPTY`/`EBUSY`/`ESTALE` retry and quarantine path. In the primary run, both
active staging roots disappeared and finalize returned normally. The NAS still
required quarantine, leaving diagnostic siblings:

| View | Quarantined files | Bytes |
| --- | ---: | ---: |
| Waveform | 12 | 4,595,326 |
| LongCat | 12 | 69,223 |

The waveform sibling is under
`$DYNAMIC_HOME/anydataset/materialize/wmt19/moss_tts/waveform/train[:4]`; the
LongCat sibling mirrors it under `longcat/train[:4]`. They are not used for
resume. Publication is now correct, but large production runs need a deliberate
stale-directory garbage-collection policy.

## Decision

- Keep the source-owned `WMT19().synthesize().tokenize()` API and its explicit
  waveform-then-token publication sequence.
- Treat MOSS source/model startup and paired generation as the primary
  performance targets. Store commit and ready reads are secondary at this scale.
- Separate provider lifetimes, or add explicit eviction, before targeting GPUs
  close to 24 GiB; the combined process currently retains MOSS during LongCat.
- Keep the AnyDataset cleanup retry/quarantine fix. Do not put aggressive
  recursive deletion back into the publication path.
- Run a clean A100 benchmark over a materially larger split before changing
  batch defaults or the canonical payload format.

Raw evidence remains in both run roots: `reports/summary.json`, the supporting
`reports/ready_1000.json`, `reports/gpu_waveform_online.csv`,
`reports/gpu_longcat_online.csv`, `gpu_telemetry.log`, and runner logs.
