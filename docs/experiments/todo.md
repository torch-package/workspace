# Experiment TODO

## P0: WMT19 Qwen cycle-v1 codec prefixes

- id: workspace-wmt19-qwen-cycle-v1-codecs
- priority: P0
- rationale: S2ST stage 1 的 ASR + TTS + MT replay 需要复旦默认 cycle-v1 speech 的对齐 BiCodec/GLM4 committed prefixes。
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh zh-en {bicodec|glm4}`
- num_gpus: 2
- gpu: 2xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 145
- estimated_hours: 6
- monitor: Fudan 145 PIDs 1866862 (BiCodec/cuda:6) and 1878128 (GLM4/cuda:7); per-view status, producer logs, and `nvidia-smi`
- ready_gate: Workspace `a8fbb87` and S2S `0cf7625` are published; observer resolves `cycle_v1`; waveform `zh-en` exposes 3,521 committed pairs; BiCodec has committed a readable prefix; GLM4 identity and source root are pinned
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/tokenizer/{bicodec,glm4}/branches/zh-en`
- host: 145
- cuda_visible_devices: 6,7
- started_at: 2026-08-11T03:17:00+08:00
- task: Materialize both tokenizer views through the currently committed cycle-v1 waveform prefix, verify aligned sample IDs and schemas, then unblock the S2ST stage 1 real-data smoke.

## P1: WMT19 CosyVoice vLLM concurrency probe

- id: workspace-wmt19-cosyvoice-vllm-concurrency
- priority: P1
- rationale: Real-device throughput and memory evidence is required before selecting a production concurrency for CosyVoice waveform materialization.
- state: probe
- entry: `jobs/wmt19/translation/speech/produce.sh zh-en --load-vllm --max-concurrency <1|2|4|8> --max-new-samples <bounded-prefix>`
- num_gpus: 1
- gpu: probe
- min_vram_gb_per_gpu: unknown
- preferred_hosts: 144,145
- estimated_hours: 1
- monitor: producer JSON events, elapsed time, committed samples, process logs, and `nvidia-smi`
- ready_gate: local fake-model concurrency/order tests, focused workspace tests, Ruff, BasedPyright, and shell syntax pass; then verify the pinned CosyVoice runtime and prompt asset on the target host
- output_root: `$DYNAMIC_HOME/debug/wmt19-cosyvoice-vllm-concurrency`
- task: Run identical bounded CosyVoice2 and CosyVoice3 prefixes with max_concurrency 1/2/4/8, record pairs/s, generated audio seconds/s, peak VRAM, and failures, and recommend the best value per tested GPU while checking Flow/HiFT contention.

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
- min_vram_gb_per_gpu: 17
- preferred_hosts: 144,145
- estimated_hours: 0.5
- monitor: per-branch AnyDataset filter progress, generated summary JSON, and `nvidia-smi`
- ready_gate: local Ruff, BasedPyright, shell syntax, and focused tests pass; the formal cycle-speaker v1 prefixes contain 3,290 zh-en and 2,162 en-zh model-v2-selected pairs; result 013 validates true SpeechQuality/Whisper batching through batch 16 on RTX 4090 D; AnyTrain `0517640` and AnyDataset `905a553` are published; publish the compatible Workspace revision before launch
- output_root: `$DYNAMIC_HOME/debug/wmt19-translation-speech-audit-v1`
- observed: Result 013 recommends batch 16, one reader worker and one writer on a 24 GB card. On the matched 32-pair/726-audio-second range, batch 8 reached 1.814 pair/s and batch 16 reached 2.450 pair/s; batch 32 OOMed. Batch 16 reserved 16.26 GB Torch memory. Active GPU telemetry averaged 55.7% SM for the batch-8/16 run. No FlashAttention2 was used.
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
