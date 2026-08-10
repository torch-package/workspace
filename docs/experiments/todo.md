# Experiment TODO

## P1: WMT19 MOSS translation-speech clean throughput

- id: workspace-wmt19-moss-translation-speech-benchmark
- priority: P1
- rationale: MOSS now has the required source-reference translation path, but production selection needs uncontended normalized throughput after 24 GiB singleton OOM and generic sharding failure.
- state: running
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

## P1: WMT19 translation speech quality audit

- id: workspace-wmt19-translation-speech-quality-audit
- priority: P1
- rationale: The two formal launch-time-default Qwen speech branches now expose more than 1,000 committed pairs, so ASR and MOS distributions can gate downstream filtering before codec consumption expands.
- state: probe
- entry: `jobs/wmt19/translation/speech/filter/audit_v1.sh audit --branch both --samples 1000`
- num_gpus: 1
- gpu: 1x4090-24GB
- min_vram_gb_per_gpu: 11
- preferred_hosts: 144,145
- estimated_hours: 3
- monitor: per-branch AnyDataset filter progress, generated summary JSON, and `nvidia-smi`
- ready_gate: local Ruff, BasedPyright, shell syntax, and focused tests pass; the formal cycle-speaker v1 prefixes contain 3,290 zh-en and 2,162 en-zh model-v2-selected pairs; pinned Whisper large-v3 and UTMOS22 passed a real three-pair smoke on an 11 GB card; publish the compatible workspace revision before launch
- output_root: `$DYNAMIC_HOME/debug/wmt19-translation-speech-audit-v1`
- observed: 122 GPU5 RTX 2080 Ti smoke used no FlashAttention2; cold pair 37.3 s after cached artifacts were present, following warm pairs took 5.64 s and 5.52 s, peak CUDA allocated memory was 9.40 GB, and labels were reject/accept/accept.
- task: Publish the validated workspace revision, then audit the first 1,000 model-v2-selected pairs in each formal v1 branch on a 24 GB card and summarize labels, flags, WER/chrF/BLEU, UTMOS, and duration distributions.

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
