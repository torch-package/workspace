# Common Voice GLM4 Materialization Throughput

> Historical scalar-forward baseline. The GLM4 provider now uses a true padded
> batch with a new provider identity. The `batch_size=4` recommendation below
> applies only to the measured per-sample-forward implementation and must not be
> used for the new path. The current result and production recommendation are
> recorded in [result 011](011-common-voice-glm4-true-batch.md).

## Outcome

On Fudan host `145`, GPU 7 (RTX 4090 D 24 GB), the Common Voice GLM4 materializer completed an isolated 1,024-row prefix with no OOM, writer backpressure or provenance errors. The initial operating point is outer `batch_size=4`, eight decode workers, `prefetch_factor=2`, one writer and `commit_samples=1024`.

The tested path is a backend/materializer probe only. The remote workspace checkout was `44862632`; it did not yet contain the committed GLM4 registry, so the probe injected the descriptor transiently. The descriptor matched AnyTrain's `glm4` identity and `rvq_0` spec. No canonical Common Voice root was touched.

## Environment

- Runtime: `/mnt/pami202/zhuyin/dynamic/envs/py312-cu124-bicodec-glm4-debug/conda`.
- Python 3.12.13, Torch 2.5.1+cu124, Transformers 4.44.1.
- AnyDataset checkout: `c591f528`; AnyTrain checkout: `431668b`.
- GLM-4-Voice source: `eb00ce9`; weights: `zai-org/glm-4-voice-tokenizer` revision `a5f2404e63c84e92f5238908e1706316324ebafa`.
- Source: Common Voice `train`, 1,177,171 rows.
- Debug root: `$DYNAMIC_HOME/debug/common-voice-glm4-throughput-20260810`.

## Batch Sweep

Each point used the same first 128 source rows in a fresh isolated store. The structured materializer timings are service measurements; wall throughput is `processed_samples / elapsed_seconds`.

| Outer batch | Materializer seconds | Provider setup | Provider sample/s | Loader sample/s | Writer sample/s | Wall sample/s | OOM | Backpressure |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.761 | 2.710 | 51.09 | 50.51 | 172.02 | 14.61 | 0 | 0 s |
| 4 | 8.943 | 2.864 | 50.56 | 49.92 | 189.01 | 14.31 | 0 | 0 s |
| 8 | 11.214 | 2.597 | 27.26 | 42.94 | 184.83 | 11.41 | 0 | 0 s |

GLM4's wrapper deliberately performs canonical single-sample extraction inside an outer batch. Increasing the outer batch therefore does not create a true batched model call; batch 8 was slower in this prefix. Batch 4 is the recommended compromise, with batch 1 effectively tied on the short sweep.

## 1,024-Row Steady Run

The selected batch-4 configuration processed 1,024 rows in 24.386 materializer seconds:

- provider setup: 3.898 s;
- provider service: 65.43 sample/s;
- loader service: 344.84 sample/s;
- writer service: 1,062.19 sample/s;
- wall throughput: 41.99 sample/s;
- OOM count: 0;
- writer backpressure: 0 s.

Torch reported a peak of 1,519 MiB allocated and 1,564 MiB reserved. An external 200 ms `nvidia-smi` trace on the same GPU observed 3,675 MiB total device usage and 68% peak utilization during the batch-1 sweep. The measured memory leaves a large margin on a 24 GB card, but a longer-audio prefix and a different Transformers/runtime build still require a fresh smoke.

At the measured steady rate, a naive full-train extrapolation is about 7.8 hours for 1,177,171 rows; this is only a planning estimate and excludes cache cold starts, failures and source/storage variance.

## Readback Gate

The 1,024-row debug store reported `completed_samples=1024`, `expected_samples=1177171`, `sealed=false`. Reopening it returned length 1,024. Rows 0, 511 and 1,023 exposed `torch.int64` GLM4 tensors with shapes `[63,1]`, `[124,1]` and `[56,1]`; all observed IDs were within `[0,16384)`.

Artifacts:

- `$DYNAMIC_HOME/debug/common-voice-glm4-throughput-20260810/stores/batch4-1024`
- `$DYNAMIC_HOME/debug/common-voice-glm4-throughput-20260810/anydataset/logs/`
- `$DYNAMIC_HOME/debug/common-voice-glm4-throughput-20260810/telemetry/batch1.csv`
