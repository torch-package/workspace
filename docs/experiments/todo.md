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
- gpu: shared 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 6
- preferred_hosts: 121
- estimated_hours: 240
- monitor: Fudan 121 PID 2367307 on shared physical GPU1; `model-v2-filter/zh-en.log`, translation-filter status, and `nvidia-smi`
- ready_gate: translation `zh-en` committed prefix is readable; translation-quality profile GPU import passed; model-v2 batch 512 and zero workers peak at 5,014 MB; both directions use 9,932 MB together on a 24 GB card
- output_root: `$ANYDATASET_HOME/cache/filters`
- host: 121
- cuda_visible_devices: 1
- started_at: 2026-08-15T17:52:34+08:00
- resumed_at: 2026-08-16T18:01:28+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- observed: resumed after the prior `/mnt/pami202` ENOSPC exit and publication of the verified `translation_quality` runtime index. Coverage advanced from 7,028,619 to 7,032,325 decisions in the first verified windows; the current source prefix is 7,181,155 and remains live and unsealed.
- task: Follow the growing zh-en translation branch through source seal, then verify complete decision coverage and a fixed accepted read.

## P1: WMT19 en-zh online translation filter

- id: workspace-wmt19-translation-filter-en-zh
- priority: P1
- rationale: Publish the growing model-v2 decision prefix so downstream readers can consume accepted en-zh translations before the full translation source is sealed.
- state: running
- entry: `jobs/wmt19/translation/filter/model_v2.sh produce --branch en-zh --batch-size 512 --num-workers 0`
- num_gpus: 1
- gpu: shared 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 6
- preferred_hosts: 121
- estimated_hours: 240
- monitor: Fudan 121 PID 2367399 on shared physical GPU1; `model-v2-filter/en-zh.log`, translation-filter status, and `nvidia-smi`
- ready_gate: translation `en-zh` committed prefix is readable; translation-quality profile GPU import passed; model-v2 batch 512 and zero workers peak at 5,014 MB; both directions use 9,932 MB together on a 24 GB card
- output_root: `$ANYDATASET_HOME/cache/filters`
- host: 121
- cuda_visible_devices: 1
- started_at: 2026-08-15T17:52:34+08:00
- resumed_at: 2026-08-16T18:01:28+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- observed: resumed after the prior `/mnt/pami202` ENOSPC exit and publication of the verified `translation_quality` runtime index. Coverage advanced from 7,245,173 to 7,248,443 decisions in the first verified windows; the current source prefix is 7,303,908 and remains live and unsealed.
- task: Follow the growing en-zh translation branch through source seal, then verify complete decision coverage and a fixed accepted read.

## P1: WMT19 zh-en Qwen translation speech

- id: workspace-wmt19-qwen-translation-speech-zh-en
- priority: P1
- rationale: Materialize filtered zh-en translation pairs as reusable Qwen speech while the model-v2 accepted selection continues to grow.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech.sh zh-en --qwen-lineage cycle_v3 --device cuda:0 --batch-size 4 --fragment-samples 64 --num-workers 0 --write-workers 1 --write-prefetch 2`
- num_gpus: 1
- gpu: 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 144
- estimated_hours: 700 for the currently visible prefix; increases with the live upstream selection
- monitor: Fudan 144 PID 3834585 on physical GPU1; `qwen-tts/zh-en-cycle-v3.log`, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; restart passed; result 018 verified replica scaling; results 019 and 020 verified generic batched payload and stable-identity reads through the filtered live input
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/branches/zh-en`
- host: 144
- cuda_visible_devices: 1
- started_at: 2026-08-16T18:16:37+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- anytrain_revision: `ce9e81b`
- observed: after the staging migration and capacity cleanup, a controlled restart published the recovered dense prefix from 95,346 to 95,523 without recomputation. The new producer resumed 95,716 completed staging rows, then wrote its first 64-row fragment through staging row 95,780 and advanced the public catalog to 95,619. Provider work is about 0.6 pair/s; the remaining staging/catalog difference is resumable completed work beyond holes in the dense prefix.
- task: Monitor sustained single-replica production and recurring upstream NFS failures; preserve both the staging completion set and public catalog watermark when restarting.

## P1: WMT19 en-zh Qwen translation speech

- id: workspace-wmt19-qwen-translation-speech-en-zh
- priority: P1
- rationale: Materialize filtered en-zh translation pairs as reusable Qwen speech while the model-v2 accepted selection continues to grow.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech.sh en-zh --qwen-lineage cycle_v3 --device cuda:0 --batch-size 4 --fragment-samples 64 --num-workers 0 --write-workers 1 --write-prefetch 2`
- num_gpus: 1
- gpu: 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 121
- estimated_hours: 700 for the currently visible prefix; increases with the live upstream selection
- monitor: Fudan 121 PID 2490789 on physical GPU2; `qwen-tts/en-zh-cycle-v3.log`, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; filtered live-reader status and durable resume passed; results 019 and 020 verified the single-device direct path keeps payload and stable-identity reads batched
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/branches/en-zh`
- host: 121
- cuda_visible_devices: 2
- started_at: 2026-08-16T18:16:37+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- anytrain_revision: `ce9e81b`
- observed: the prior long runner stopped on ENOSPC at row 27,136 and a bounded smoke committed row 27,137. After capacity cleanup, production advanced through 27,585; a controlled restart resumed exactly there, committed its first 64-row fragment through row 27,649, and continued through at least row 27,841. The hot provider remains about 0.6-0.7 pair/s.
- task: Monitor sustained en-zh production and recurring upstream NFS failures; preserve the current durable watermark when restarting.

## P1: WMT19 bidirectional Qwen-speech BiCodec view

- id: workspace-wmt19-qwen-speech-bicodec
- priority: P1
- rationale: Materialize both growing translation-speech directions through one long-lived BiCodec provider so downstream training can consume aligned semantic/global tokens without duplicate model residency.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0 --batch-size 24 --branch-samples 1024 --commit-samples 64`
- num_gpus: 1
- gpu: 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 144
- estimated_hours: 240; catches up quickly, then follows the growing Qwen speech prefixes
- monitor: Fudan 144 PID 3735615 on physical GPU4; `wmt19-translation-speech-tokenizers/qwen-bicodec-bidirectional-144-gpu4.log`, per-branch tokenizer status, and `nvidia-smi`
- ready_gate: Workspace `8560b84`, AnyTrain `204d05d`, and the isolated `bicodec` profile are published; a real two-direction smoke committed row 1 in both stores after the shared padded-length device fix
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/tokenizer/bicodec`
- host: 144
- cuda_visible_devices: 4
- started_at: 2026-08-16T17:32:41+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- anytrain_revision: `204d05d`
- observed: the single GPU4 follower advanced zh-en through row 3,073 and en-zh through at least row 2,337. The hot provider sustains about 4.3-5.3 pair/s; resilient 24-to-12/6 splits preserve progress after oversized-batch OOMs, with 64-row durable commits.
- task: Monitor the two-direction follower through backlog catch-up, verify en-zh progress after the first 1,024-row branch quantum, and retain 64-row durable commits for resume.

## P1: WMT19 bidirectional Qwen-speech GLM4 view

- id: workspace-wmt19-qwen-speech-glm4
- priority: P1
- rationale: Materialize both growing translation-speech directions through one long-lived GLM4 provider so downstream training can consume aligned codec tokens without separate per-direction model processes.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh glm4 --device cuda:0 --batch-size 16 --branch-samples 1024 --commit-samples 64`
- num_gpus: 1
- gpu: shared 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 8
- preferred_hosts: 144
- estimated_hours: 240; catches up quickly, then follows the growing Qwen speech prefixes
- monitor: Fudan 144 PID 3725063 on physical GPU5; `wmt19-translation-speech-tokenizers/qwen-glm4-bidirectional-144.log`, per-branch tokenizer status, and `nvidia-smi`
- ready_gate: Workspace `8560b84`, AnyTrain `204d05d`, the isolated `glm4` profile, and the pinned source checkout are published; a real two-direction smoke committed row 1 in both stores after the shared padded-length device fix
- output_root: `$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train/tokenizer/glm4`
- host: 144
- cuda_visible_devices: 5
- started_at: 2026-08-16T17:21:19+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- anytrain_revision: `204d05d`
- observed: the GPU5 follower advanced zh-en through row 2,049 and en-zh through at least row 1,409 without OOM. The current hot provider sustains about 2.5 pair/s with about 6.4 GiB board memory and recurring 64-row commits.
- task: Monitor the two-direction follower through backlog catch-up, verify en-zh progress after the first 1,024-row branch quantum, and retain 64-row durable commits for resume.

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
