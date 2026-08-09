# Common Voice BiCodec Materialization Efficiency

## Outcome

On Fudan host `145` with RTX 4090 D 24 GB devices, use the following measured
starting point for Common Voice BiCodec materialization:

```text
batch_size=32
num_workers=4
prefetch_factor=2
write_workers=1
HF_HUB_OFFLINE=1  # only when the pinned BiCodec assets are already complete
```

The 4,096-sample single-device run reached `32.55 sample/s` end to end and
`37.80 sample/s` inside the provider boundary. The same prefix on four devices
reached `53.82 sample/s` end to end, a `1.65x` wall-clock speedup. The four
provider workers sustained `24.46-24.99 sample/s` each, equivalent to about
`97.9 sample/s` of concurrent provider capacity or `2.59x` the single-device
provider rate. Concurrent model loading and lower per-device provider
efficiency prevent linear scaling.

The tested prefix contains `24,781.31` seconds of audio. End-to-end audio
throughput was therefore `196.95 audio-s/s` on one device and
`325.58 audio-s/s` on four devices. A single long producer that amortizes one
model load projects to about 9.4 hours on one 4090 D or 4.2 hours on four for
all `1,177,171` samples, using the measured elapsed time after the critical
provider load. These are capacity projections, not a completed full-corpus run.

Observed peak memory at batch 32 was `4,589 MiB` on one device. The four-device
probe observed `3,223-4,341 MiB` per device. Reserve at least 6 GiB per device
for the measured configuration; this is a scheduling floor, not an OOM
boundary. No run emitted an OOM split, output-queue block or writer
backpressure event.

## Scope

- host: Fudan `145`;
- devices: one or four NVIDIA RTX 4090 D 24 GB GPUs;
- runtime: `/mnt/pami202/zhuyin/dynamic/envs/py312-cu124/conda`, Python 3.12,
  Torch `2.5.1+cu124`;
- workspace: `44862632e8b0b7e1471ae3524db962bc875aad31`;
- AnyDataset: `c591f528f9235a2d0208f151c9a696c8ed1e13d2`;
- AnyTrain: `431668ba3b1c7f4d696a59e6686601f0ac50d300`;
- source: Common Voice `26.0-2026-06-12`, `train`, `en` plus `zh-CN`,
  `1,177,171` samples;
- tokenizer: `SparkAudio/Spark-TTS-0.5B` revision
  `642071559bfc6346c2359d19dcb6be3f9dd8a05d`;
- store schema: `AudioView.BICODEC` with `semantic` and `global` streams.

The remote workspace revision predates the local registry addition for
`bicodec`. The probe registered the exact pinned local descriptor in-process,
then used the public `CommonVoice().tokenize(...).produce(...)` path and the
shared `ViewMaterializer`. It did not patch the remote checkout or write a
canonical store. Production remains gated on publishing the compatible
workspace change.

## Batch Sweep

All sweep points processed the same first 64 samples with one GPU, four decode
workers, prefetch factor 2, one writer and a complete local model cache.

| Batch | Provider load | Provider sample/s | Wall sample/s | OOM | Backpressure |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.03 s | 22.73 | 4.01 | 0 | 0 s |
| 8 | 8.70 s | 22.18 | 4.38 | 0 | 0 s |
| 32 | 8.19 s | 22.65 | 4.48 | 0 | 0 s |

BiCodec does not expose the padded-tokenizer capability used by the current
length-aware codec path. Common Voice clips in one outer batch therefore
usually become distinct exact-length groups and codec calls remain effectively
per sample. Provider throughput differs by less than 3% across the measured
batch points. Batch 32 is the best measured end-to-end setting because it
reduces loader scheduling overhead, but increasing it should not be expected
to improve model throughput and would increase padded host-memory exposure.

The 64-sample points are dominated by model setup and warmup. The larger runs
below are the capacity evidence.

## Steady Runs

| Devices | Samples | Audio seconds | Load critical path | Provider sample/s | Wall sample/s | Wall audio-s/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 6,225.55 | 8.24 s | 34.70 | 24.03 | 146.09 |
| 4 | 1,024 | 6,225.55 | 22.07 s | 21.64-22.98/device | 24.55 | 149.28 |
| 1 | 4,096 | 24,781.31 | 8.33 s | 37.80 | 32.55 | 196.95 |
| 4 | 4,096 | 24,781.31 | 23.98 s | 24.46-24.99/device | 53.82 | 325.58 |

Four devices do not help a 1,024-sample window because every worker receives
only 256 samples and the concurrent load dominates. At 4,096 samples the load
is better amortized and the wall speedup reaches `1.65x`. For production, keep
one process alive across a large target prefix and use durable commits within
that run; repeatedly launching four models for small increments wastes most of
the available compute scaling.

On the single-device 4,096 run, reader and writer service reached `1,067.8`
and `1,903.2 sample/s`, compared with `37.80 sample/s` at the provider. On four
devices they remained `293.6` and `1,055.5 sample/s`, while the workers spent
`40.98-41.86` seconds in provider calls. Reader, writer and NAS output are not
the primary bottlenecks for this configuration.

One-second telemetry on the 1,024-sample probes observed `40.8%` mean active
SM utilization on one GPU and roughly `19.5-23.7%` per GPU on four. This agrees
with the lower per-device provider rate under concurrent execution. More decode
workers or writers are not supported by the measured attribution; optimize the
BiCodec provider or use longer multi-device windows before increasing either.

## Cold Start

Without offline mode, an 8-sample smoke spent `176.45` seconds loading the
provider because Hugging Face revision lookup retried an unavailable network
before falling back to the complete local directory. With
`HF_HUB_OFFLINE=1`, subsequent provider loads took `8.19-10.03` seconds on one
device and `21.27-23.98` seconds on four devices loaded concurrently.

Offline mode is recommended only after the pinned assets have been verified.
Otherwise the producer should fail clearly for missing assets instead of
silently substituting a different revision.

## Validation And Evidence

Host `121` opened the four-device store from the shared debug root and read all
4,096 samples. The first and last rows retained their text; their semantic
streams were variable-length `[T, 1]` `int64` tensors and their global streams
were fixed `[32, 1]` `int32` tensors. Observed values remained inside the pinned
8,192/4,096 vocabularies.

- benchmark root:
  `$DYNAMIC_HOME/debug/common_voice_bicodec_benchmark_20260810`;
- single-device 4,096 events:
  `$ANYDATASET_HOME/logs/20260810-041536-3983988/events.jsonl`;
- four-device 4,096 events:
  `$ANYDATASET_HOME/logs/20260810-041811-3987945/events.jsonl`;
- telemetry:
  `single1024_gpu.csv`, `four1024_gpu.csv`, and `batch32_gpu.csv` under the
  benchmark root;
- isolated stores: `<benchmark-root>/{single4096,four4096}/store`.
