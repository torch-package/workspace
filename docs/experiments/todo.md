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
- monitor: Fudan 145 PIDs 18229 (zh-en/cuda:0) and 182354 (en-zh/cuda:5); per-branch logs, workspace translation status, and `nvidia-smi`
- ready_gate: anydataset batch 1024 benchmark, real WMT19 two-direction smoke, workspace fixed/live read, and 1024-row resume passed
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/machine_translation/qwen3-0.6b/train`
- host: 145
- cuda_visible_devices: 0,5
- started_at: 2026-08-10T07:14:12+08:00
- anydataset_revision: `cc40c67` (cost-aware planner preserves oldest pending index so dense segment publication cannot starve)
- batch_budget: `max_batch_memory=55,000` exact prompt-plus-generation cost; `batch_size=1024`; `fragment_samples=1024`
- observed: both producers remain active. At 2026-08-14 20:12 +08:00, their committed translation prefixes were 5,915,648/25,984,574 (zh-en) and 6,020,096/25,984,574 (en-zh). The earlier live-reader probe opened both branches in 0.16s and batch-read 256 rows in 0.28s.
- task: Monitor both full-corpus producers through completion, then seal the source and record actual prompt/generated token throughput, peak memory, and final read verification. Token-count profiling must use the producer's resolved local Qwen snapshot rather than a bare Hub repo id.

## P1: WMT19 zh-en online translation filter

- id: workspace-wmt19-translation-filter-zh-en
- priority: P1
- rationale: Publish the growing model-v2 decision prefix so downstream readers can consume accepted zh-en translations before the full translation source is sealed.
- state: running
- entry: `jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --batch-size 512 --num-workers 0`
- num_gpus: 1
- gpu: shared 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 6
- preferred_hosts: 145
- estimated_hours: 240
- monitor: Fudan 145 PID 3258419 on shared physical GPU7; `model-v2-filter/zh-en.log`, translation-filter status, and `nvidia-smi`
- ready_gate: translation `zh-en` committed prefix is readable; translation-quality profile GPU import passed; model-v2 batch 512 and zero workers peak at 5,014 MB; both directions use 9,932 MB together on a 24 GB card
- output_root: `$ANYDATASET_HOME/cache/filters`
- host: 145
- cuda_visible_devices: 7
- started_at: 2026-08-15T17:52:34+08:00
- workspace_revision: `abfac71`
- anydataset_revision: `ec790c7`
- observed: restarted from the committed prefix after the unified read-path rollout; coverage advanced from at least 3,003,919 to 3,006,727 decisions while the upstream source remained live and unsealed.
- task: Follow the growing zh-en translation branch through source seal, then verify complete decision coverage and a fixed accepted read.

## P1: WMT19 en-zh online translation filter

- id: workspace-wmt19-translation-filter-en-zh
- priority: P1
- rationale: Publish the growing model-v2 decision prefix so downstream readers can consume accepted en-zh translations before the full translation source is sealed.
- state: running
- entry: `jobs/wmt19/translation/filter/model_v2.sh produce --branch en-zh --batch-size 512 --num-workers 0`
- num_gpus: 1
- gpu: shared 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 6
- preferred_hosts: 145
- estimated_hours: 240
- monitor: Fudan 145 PID 3258420 on shared physical GPU7; `model-v2-filter/en-zh.log`, translation-filter status, and `nvidia-smi`
- ready_gate: translation `en-zh` committed prefix is readable; translation-quality profile GPU import passed; model-v2 batch 512 and zero workers peak at 5,014 MB; both directions use 9,932 MB together on a 24 GB card
- output_root: `$ANYDATASET_HOME/cache/filters`
- host: 145
- cuda_visible_devices: 7
- started_at: 2026-08-15T17:52:34+08:00
- workspace_revision: `abfac71`
- anydataset_revision: `ec790c7`
- observed: restarted from the committed prefix after the unified read-path rollout; coverage advanced from at least 3,322,099 to 3,324,372 decisions while the upstream source remained live and unsealed.
- task: Follow the growing en-zh translation branch through source seal, then verify complete decision coverage and a fixed accepted read.

## P1: WMT19 zh-en Qwen translation speech

- id: workspace-wmt19-qwen-translation-speech-zh-en
- priority: P1
- rationale: Materialize filtered zh-en translation pairs as reusable Qwen speech while the model-v2 accepted selection continues to grow.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech.sh zh-en --qwen-lineage cycle_v3 --devices cuda:0 cuda:1 cuda:2 --batch-size 4 --fragment-samples 64 --num-workers 0 --write-workers 1 --write-prefetch 2`
- num_gpus: 3
- gpu: 3xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 144
- estimated_hours: 700 for the currently visible prefix; increases with the live upstream selection
- monitor: Fudan 144 PID 1383582 on physical GPUs 1,4,5; `qwen-tts/zh-en-cycle-v3.log`, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; restart passed; single-card production and the two-card replica benchmark in result 018 committed complete fragments; result 019 verified the filtered live reader is provider-bound
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/branches/zh-en`
- host: 144
- cuda_visible_devices: 1,4,5
- started_at: 2026-08-15T15:42:18Z
- workspace_revision: `5ff3633`
- anydataset_revision: `a77b595` (the active three-replica process preserves batched map reads; the shared checkout is now `8c15fa0`)
- anytrain_revision: `ce9e81b`
- observed: the current three-replica process resumed at row 7,508 and reached durable row 8,806 by 2026-08-16 00:05 +08:00. After the generic batched-map fixes, its reader reports 0.05 s per four-pair batch while the provider remains about 0.7 pair/s; result 019 records the matched diagnosis. Peak per-card board memory remains about 21,336 MiB.
- task: Monitor sustained three-replica production and recurring upstream NFS failures; preserve the current durable watermark when restarting.

## P1: WMT19 en-zh Qwen translation speech

- id: workspace-wmt19-qwen-translation-speech-en-zh
- priority: P1
- rationale: Materialize filtered en-zh translation pairs as reusable Qwen speech while the model-v2 accepted selection continues to grow.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech.sh en-zh --qwen-lineage cycle_v3 --devices cuda:0 --batch-size 4 --fragment-samples 64 --num-workers 0 --write-workers 1 --write-prefetch 2`
- num_gpus: 1
- gpu: 1xRTX-4090D-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 145
- estimated_hours: 700 for the currently visible prefix; increases with the live upstream selection
- monitor: Fudan 145 PID 1413456 on physical GPU3; `qwen-tts/en-zh-cycle-v3.log`, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; filtered live-reader status and durable resume passed; result 019 verified the single-device direct path keeps batched map reads
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/branches/en-zh`
- host: 145
- cuda_visible_devices: 3
- started_at: 2026-08-15T23:59:03+08:00
- workspace_revision: `5ff3633`
- anydataset_revision: `8c15fa0`
- anytrain_revision: `ce9e81b`
- observed: restarted at the durable row-832 boundary after deploying the final direct-map batching fix, then committed row 896. Subsequent four-pair reader batches fell from 3.2-4.2 s to 0.05-0.06 s while provider throughput remained about 0.7 pair/s. The filtered live input is now provider-bound without source-cache writes.
- task: Monitor sustained en-zh production and recurring upstream NFS failures; preserve the current durable watermark when restarting.

## P0: Common Voice LongCat first committed prefix

- id: workspace-common-voice-longcat-prefix
- priority: P0
- rationale: Common Voice tokenized 首个 committed prefix 是共享数据集入口，probe 通过前下游消费方依赖缺失。
- state: probe
- entry: `jobs/common_voice/tokenizer/longcat.sh`
- num_gpus: 6
- gpu: 6xRTX-3090-24GB
- min_vram_gb_per_gpu: 20
- preferred_hosts: 125
- estimated_hours: 0.5
- monitor: no active job; lifecycle, length-aware batching, OOM fallback and resume evidence is recorded in `docs/experiments/results/005-common-voice-longcat-throughput-resume.md` and `docs/experiments/results/007-common-voice-longcat-batch-sweep.md`
- ready_gate: compatible workspace, AnyDataset and AnyTrain feature revisions pass the single-device length-aware batch sweep, OOM fallback and restart probe; publish an integrated revision, then complete the public six-device producer path in a clean remote checkout
- output_root: `$STATIC_HOME/datasets/common_voice_tokenized/longcat/en/train`
- task: Publish the compatible revisions, run the six-device 10k producer with batch 8 and eight decode workers on 24 GB cards, then repeat cross-host read verification for the new committed prefix.
