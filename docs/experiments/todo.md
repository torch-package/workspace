# Experiment TODO

## P1: S2ST generated quality-gate smoke

- id: workspace-s2st-quality-gate-smoke
- priority: P1
- rationale: 首个真实 source/translation/translation-filter/speech/speech-filter 闭环用于验证生成后 decisions、稳定 pair lineage 和审计 metrics。
- state: probe
- entry: `jobs/s2st/producer.sh {source,translation,translation_filter,speech,speech_filter}`
- num_gpus: 1
- gpu: 1x4090-24GB
- min_vram_gb_per_gpu: unknown
- preferred_hosts: 144
- estimated_hours: 1
- monitor: foreground factory logs + profiles JSONL + nvidia-smi
- ready_gate: branch merged and pushed; local full tests pass; 144 has one clean GPU; staging root is empty; shared py312-cu129 runtime imports WMT19 model_v2, Qwen translation/TTS, Whisper and AnyTrain evaluators
- output_root: `$DYNAMIC_HOME/debug/s2st-quality-gate-smoke/<run>`
- task: 在 144 顺序生成两个 source family，推进两道生成后 decision window，并抽查 accept/review/reject reason 与 waveform preview。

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
