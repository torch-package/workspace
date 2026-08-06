# WMT19 Dynamic MOSS/LongCat View Performance

## Objective

Measure the new source-owned dynamic chain on real Fudan hardware:

```python
WMT19(split="train[:4]").synthesize("moss").tokenize("longcat")
```

The probe must distinguish logical access from physical publication. Online
`load()` generates requested samples and starts an asynchronous full-universe
sweep; `close()` waits for dense staging coverage but does not publish. A later
`finalize()` must reuse those fragments and atomically publish the canonical
store.

## Environment

- Host: Fudan `121`, one A100 40 GB selected after a clean `nvidia-smi` check.
- Runtime: shared `py312-cu129-moss-tts` environment.
- Source: pinned WMT19 revision already present in the shared Hugging Face cache.
- Providers: pinned MOSS-TTS, MOSS Audio Tokenizer, and LongCat snapshots.
- Output: a unique `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/...`
  resource root; never the canonical `$STATIC_HOME` dataset path.
- Entry: `jobs/wmt19_tts/dynamic/moss_longcat_probe.sh`.

## Measurements

For both paired waveform synthesis and two-role LongCat tokenization, record:

1. preflight `status()` latency and initial coverage;
2. online `load()`/model-open latency;
3. first requested sample latency;
4. `close()` background-drain latency and full-universe samples/s;
5. GPU utilization, memory, and power telemetry during online work;
6. post-close coverage before publication;
7. explicit `finalize()` publication time and final status;
8. ready-store cold scalar latency, repeated sequential/random scalar
   throughput, reordered/duplicate `__getitems__` throughput, and store size.

MOSS produces source and target waveforms separately for each pair, so the
report includes both pair samples/s and generated waveform outputs/s. LongCat
also processes source and target audio roles independently.

## Correctness gates

- Fresh status is `completed=0`, `finalized=false` for each physical view.
- Online close reaches `completed=expected` while remaining unfinalized.
- Explicit finalize reaches `completed=expected`, `finalized=true`.
- The first waveform sample contains source and target waveform views.
- The first token sample contains source and target native LongCat
  `semantic`/`acoustic` mappings.
- LongCat starts only after the waveform canonical store is ready, so its input
  path does not recompute MOSS.
- Every store and report remains under the isolated debug run root.

## Interpretation boundary

The default `train[:4]` run is a real-provider latency and lifecycle probe, not
a statistically stable production throughput benchmark. It is sufficient to
identify model-load cost, serial paired-MOSS cost, asynchronous writer overlap,
publication overhead, schema correctness, and obvious ready-reader bottlenecks.
Any batch-size or Arrow-payload redesign requires a larger follow-up benchmark.
