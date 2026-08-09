# Experiment TODO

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
- monitor: no active job; lifecycle and batch-sweep evidence is recorded in `docs/experiments/results/005-common-voice-longcat-throughput-resume.md` and `docs/experiments/results/007-common-voice-longcat-batch-sweep.md`
- ready_gate: batch-4096 single-device and two-device scaling probes plus restart and cross-host reads passed; integrate mutually compatible workspace, AnyDataset, and AnyTrain revisions, then complete the public six-device producer path in a clean remote checkout
- output_root: `$STATIC_HOME/datasets/common_voice_tokenized/longcat/train`
- task: Integrate the compatible revisions, run the six-device 10k producer with a batch-4096 cap on 24 GB cards, then repeat cross-host read verification for the new committed prefix.
