# Experiment TODO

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
- monitor: Fudan 145 PIDs 4151462 (zh-en/cuda:0) and 4151473 (en-zh/cuda:5); per-branch logs, workspace translation status, and `nvidia-smi`
- ready_gate: anydataset batch 1024 benchmark, real WMT19 two-direction smoke, workspace fixed/live read, and 1024-row resume passed
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/machine_translation/qwen3-0.6b/train`
- host: 145
- cuda_visible_devices: 0,5
- started_at: 2026-08-10T06:42:37+08:00
- batch_budget: `max_batch_memory=55,000` exact prompt-plus-generation cost; `batch_size=1024`; `fragment_samples=1024`
- observed: resumed at 25,600 (zh-en) and 23,552 (en-zh); producer published new fragments concurrently; 60-second CUDA samples peaked at 17,172 MiB and 20,044 MiB respectively; a third process opened both `open_live()` branches in 0.16s and batch-read 256 rows in 0.28s.
- task: Monitor both full-corpus producers through completion, then seal the source and record actual prompt/generated token throughput, peak memory, and final read verification. Token-count profiling is still pending a locally cached Qwen tokenizer on the remote runtime.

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
