# Common Voice GLM4 Materialization Throughput

## Objective

Measure the current Common Voice GLM4 tokenizer materialization path on one idle Fudan 24 GB GPU. Choose a defensible initial batch size and record model-load time, end-to-end throughput, provider throughput, loader throughput, writer throughput, OOM recovery, backpressure and peak device memory before scheduling canonical production.

## Environment

- Host: Fudan `145`, one otherwise idle RTX 4090 D.
- Runtime: shared `py312-cu124-bicodec-glm4-debug` environment with Python 3.12, Torch 2.5.1+cu124 and Transformers 4.44.1.
- GLM4 source: the existing shared checkout pinned by the experiment environment; weights remain pinned by AnyTrain to `a5f2404e63c84e92f5238908e1706316324ebafa`.
- Source: Common Voice `train` through `zhuyin.datasets.common_voice.CommonVoice`.
- Output: isolated `$DYNAMIC_HOME/debug/common-voice-glm4-throughput-20260810`; canonical Common Voice tokenizer roots remain untouched.

## Method

1. Load the pinned provider from the offline environment and record warm model-load time.
2. Materialize 16 samples and reopen the committed snapshot to verify the `AudioView.GLM4` schema, row count and integer token bounds.
3. Sweep outer materializer batch sizes 1, 4 and 8 over the same first 128 source rows in independent roots, using eight decode workers and identical writer settings.
4. Select the best stable point by end-to-end and provider throughput, not GPU occupancy alone. GLM4 intentionally performs canonical single-sample extraction inside each outer batch to preserve token IDs.
5. Run a 1,024-sample isolated materialization at the selected point. Record provider/load/loader/writer timing, wall throughput, OOM count, writer backpressure and peak GPU memory from structured events and external telemetry.

## Acceptance

- The committed store reopens and returns exactly the requested rows with `AudioView.GLM4` integer IDs in `[0, 16384)`.
- No silent fallback, provenance mismatch or canonical-root write occurs.
- The result names the tested revision set and separates model load from steady provider service.
- The recommendation includes the tested device, batch/worker settings, observed peak memory and the limits of extrapolating from one source prefix.

## Probe Note

The remote workspace revision used for this probe predates the committed Common Voice GLM4 registry. The producer command injected the uncommitted workspace descriptor transiently; its `rvq_0` stream contract matched the remote AnyTrain `glm4` spec. This result therefore measures the backend/materializer path and does not by itself publish or authorize a public GLM4 job wrapper.
