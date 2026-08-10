# Experiment TODO

## P1: WMT19 MOSS translation-speech clean throughput

- id: workspace-wmt19-moss-translation-speech-benchmark
- priority: P1
- rationale: MOSS now has the required source-reference translation path, but production selection needs uncontended normalized throughput after 24 GiB singleton OOM and generic sharding failure.
- state: probe
- entry: `WMT19TranslationLanguage.synthesize("moss").produce` via the isolated translation-speech benchmark harness
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: 30
- preferred_hosts: 121
- estimated_hours: 0.5
- monitor: benchmark JSON, provider log, and one-second `nvidia-smi dmon` telemetry
- ready_gate: Workspace `881a36b`; pinned MOSS model and codec snapshots verified; Transformers dynamic-module normalizer restored; 24 GiB singleton OOM and invalid generic two-card placement recorded in result 012; require one clean 40 GiB card before launch
- output_root: `$DYNAMIC_HOME/debug/wmt19-moss-translation-speech-performance`
- task: Run 8--16 zh-en pairs at batch 1 and three-second target reference on one uncontended A100 40GB, then report cold wall time, pair/s, valid-audio realtime, codec-equivalent token/s, and peak process/device VRAM against the fixed Qwen batch-16 result.

## P1: WMT19 include oldest-pending policy probe

- id: workspace-wmt19-include-policy-probe
- priority: P1
- rationale: Verify the configurable `oldest_pending_policy=include` path on real translation-to-Qwen-TTS rows after the planner replay removed singleton fragmentation.
- state: probe
- entry: `scripts.wmt19.qwen_tts.translation_speech`
- num_gpus: 1
- gpu: 1xA100-40GB or 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 121, 125, 145
- estimated_hours: 0.5
- monitor: no active job; constrained SDPA evidence is recorded in `docs/experiments/results/012-wmt19-translation-speech-performance.md`
- ready_gate: 64-row include run on a clean 24GB-or-larger card, planned batches match the offline replay, output rows and peak memory are valid
- output_root: `$DYNAMIC_HOME/debug/wmt19-translation-speech-include-<date>-<host>-gpu<index>`
- observed: the full 64-row route completed on an otherwise empty 11GB RTX 2080 Ti with an SDPA override; planned batches were `28,20,14,2`, all rows validated, and three OOM fallbacks expanded them to seven successful provider calls. This proves correctness and removes singleton planner fragmentation, but is not throughput-comparable to the existing FlashAttention2 RTX 4090 D runs.
- task: Repeat the same 64-row zh-en include configuration on a clean 24GB-or-larger FlashAttention2 card to decide whether lower prompt padding and four planned batches improve real production throughput.

## P1: WMT19 bidirectional Qwen translation

- id: workspace-wmt19-bidirectional-translation
- priority: P1
- rationale: Publish the full bidirectional generated-text resource required before WMT19 waveform and codec production can consume LLM translations.
- state: running
- entry: `jobs/wmt19/translation/qwen3.sh`
- num_gpus: 2
- gpu: 2xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 145
- estimated_hours: 240
- monitor: Fudan 145 PIDs 4179007 (zh-en/cuda:0) and 4179009 (en-zh/cuda:5); per-branch logs, workspace translation status, and `nvidia-smi`
- ready_gate: anydataset batch 1024 benchmark, real WMT19 two-direction smoke, workspace fixed/live read, and 1024-row resume passed
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/machine_translation/qwen3-0.6b/train`
- host: 145
- cuda_visible_devices: 0,5
- started_at: 2026-08-10T07:14:12+08:00
- anydataset_revision: `cc40c67` (cost-aware planner preserves oldest pending index so dense segment publication cannot starve)
- batch_budget: `max_batch_memory=55,000` exact prompt-plus-generation cost; `batch_size=1024`; `fragment_samples=1024`
- observed: resumed from staging at 107,520 (zh-en) and 99,328 (en-zh); after the planner fix, public status advanced to 112,273 and 104,937, confirming dense catalog publication past the former 5,446 zh-en gap; both producers remain active. The earlier live-reader probe opened both branches in 0.16s and batch-read 256 rows in 0.28s. Producer model/tokenizer loading is verified; only the standalone profiler's direct Hub lookup failed offline.
- task: Monitor both full-corpus producers through completion, then seal the source and record actual prompt/generated token throughput, peak memory, and final read verification. Token-count profiling must use the producer's resolved local Qwen snapshot rather than a bare Hub repo id.

## P0: Common Voice LongCat first committed prefix

- id: workspace-common-voice-longcat-prefix
- priority: P0
- rationale: Common Voice tokenized 首个 committed prefix 是共享数据集入口，probe 通过前下游消费方依赖缺失。
- state: probe
- entry: `scripts.common_voice.tokenizer_view` plus temporary multi-device materializer probe
- num_gpus: 6
- gpu: 6xRTX-3090-24GB
- min_vram_gb_per_gpu: 20
- preferred_hosts: 125
- estimated_hours: 0.5
- monitor: no active job; lifecycle, length-aware batching, OOM fallback and resume evidence is recorded in `docs/experiments/results/005-common-voice-longcat-throughput-resume.md` and `docs/experiments/results/007-common-voice-longcat-batch-sweep.md`
- ready_gate: compatible workspace, AnyDataset and AnyTrain feature revisions pass the single-device length-aware batch sweep, OOM fallback and restart probe; publish an integrated revision, then complete the public six-device producer path in a clean remote checkout
- output_root: `$STATIC_HOME/datasets/common_voice_tokenized/longcat/train`
- task: Publish the compatible revisions, run the six-device 10k producer with batch 8 and eight decode workers on 24 GB cards, then repeat cross-host read verification for the new committed prefix.
