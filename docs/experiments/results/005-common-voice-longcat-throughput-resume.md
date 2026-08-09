# Common Voice LongCat 6-GPU Throughput and Resume

## Outcome

The six-device materializer completed a fresh 600-sample stage and then resumed
the same staging identity for another 600 samples. The second process reported
`resumed_samples=600`, `processed_samples=600`, and
`completed_samples=1200`. There were no OOM splits, output-queue stalls, or
writer backpressure events.

The accepted probe used:

- host/devices: Fudan `125`, `cuda:0` through `cuda:5`, RTX 3090 24 GB;
- runtime: `/mnt/pami202/zhuyin/dynamic/envs/py312-cu129/venv`;
- workspace: `48cded39f5f82ea266b511d978818bc9066169a1`;
- AnyDataset: `103dfc3e5fdb983129d69906797ffa9d46b207c7`;
- AnyTrain: `29dc07349de94c6a62e631906edad0bc1adbfa97`;
- source: Common Voice `train`, 1,177,171 samples;
- execution: batch size 8, commit size 64, reader workers 0, writer workers 1;
- output: `$DYNAMIC_HOME/debug/common_voice_longcat_probe_20260808/store_6gpu_600_logging_v4`.

The shared cache had to be selected explicitly as
`HF_HOME=/mnt/pami202/zhuyin/huggingface`. The runtime-family default pointed at
an empty cache and would have contaminated provider load with checkpoint
downloads.

## Performance

| Metric | Fresh `0:600` | Resume `600:1200` |
| --- | ---: | ---: |
| End-to-end elapsed | 187.89 s | 205.07 s |
| Wall throughput | 3.193 sample/s | 2.926 sample/s |
| Provider load critical path | 172.81 s | 166.14 s |
| Provider service throughput | 8.194 sample/s | 2.576 sample/s |
| Reader service throughput | 961.1 sample/s | 821.4 sample/s |
| Writer service throughput | 79.64 sample/s | 85.65 sample/s |
| Writer backpressure | 0 s | 0 s |
| Peak device memory | 3,795 MiB | 3,663 MiB |
| OOM count | 0 | 0 |

Reader time, writer time, and output-queue blocking are too small to explain the
wall time. The bottleneck is the provider boundary: about 166-173 seconds of
cold setup on the slowest worker, followed by the LongCat provider service.
The second input window was not longer audio: `0:600` contained 3,697.84 audio
seconds and `600:1200` contained 3,582.48 audio seconds. Its lower provider
rate therefore cannot be attributed to sample duration alone.

Two-second GPU telemetry during each worker's materialization window observed
3.6-3.8 GiB peaks. Mean SM utilization ranged from 8% to 36% in the fresh run
and from 3% to 9% in the resumed run, with short peaks up to 70%. The provider
boundary is not saturating the six GPUs consistently. A 4 GB scheduling floor
has insufficient safety margin; use at least 5 GB per GPU for this batch-8
configuration.

## Resume Evidence

The resumed run started with:

```text
resumed=600 | run=0
```

Its structured summary ended with:

```text
resumed_samples=600
processed_samples=600
completed_samples=1200
```

The staging fragments retain separate index ranges for `0:599` and
`600:1199`. The first prefix was not recomputed. `status()` only exposes
published snapshot coverage, so a resume probe must submit the complete target
prefix `0:1200`; submitting only `600:1200` or deriving the target from
published coverage does not express the intended prefix contract.

## Snapshot Decision

The canonical catalog remains unchanged and currently contains one snapshot:

```text
revision=0, start=0, sample_count=10000
```

The store is 69 MB and is not sealed. A 10,000-sample steady snapshot is a
reasonable default: it limits the 1.18M-sample corpus to about 118 snapshots
and amortizes the roughly 170-second six-model startup. Extrapolating only the
measured provider boundary gives approximately 23-68 minutes for 10,000
samples, before publication overhead. That range is too wide to promise a
30-minute first-snapshot SLA, but it is acceptable as a steady production
cadence. If first access from an empty store must arrive earlier, publish an
initial 1,000-sample snapshot and use 10,000-sample increments afterward.

## Version Boundary

The shared host initially combined a workspace that imports `anytrain.audio`
with pre-migration AnyTrain and AnyDataset checkouts. The accepted probe used a
temporary AnyTrain audio-migration revision and an AnyDataset branch containing
the shared performance events plus three generic migrated import paths. The
host checkouts were restored to their original main revisions after the run.

Production must first integrate a mutually compatible workspace, AnyDataset,
and AnyTrain revision set. Do not treat the temporary detached probe revisions
as a production deployment.

## Evidence

- Fresh events: `$ANYDATASET_HOME/logs/20260808-021004-2026958/events.jsonl`
- Resume events: `$ANYDATASET_HOME/logs/20260808-021832-2030523/events.jsonl`
- Fresh telemetry: `$DYNAMIC_HOME/debug/common_voice_longcat_probe_20260808/stage1_final/gpu.csv`
- Resume telemetry: `$DYNAMIC_HOME/debug/common_voice_longcat_probe_20260808/stage2_resume/gpu.csv`
- Probe stdout: the `probe.log` beside each telemetry file.
