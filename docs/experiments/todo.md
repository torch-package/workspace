# Experiment TODO

## P1: WMT19 native Qwen validation speech

- id: workspace-wmt19-qwen-native-validation-speech
- priority: P1
- rationale: Publish a validation set aligned with Qwen translation-speech training while using the official WMT19 target text directly instead of generated translation.
- state: running
- entry: `jobs/wmt19/qwen_tts/source_validation_speech.sh --device cuda:0`
- num_gpus: 1
- gpu: 1xRTX-4090D-24GB or 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 145,144,121
- estimated_hours: 2
- monitor: Fudan 145 PID 741443 on physical GPU0; `wmt19-native-validation-production-145-gpu0-df1a211.log`, source-speech status, and `nvidia-smi`
- ready_gate: local direct-chain contract tests pass; Fudan WMT19 validation fixed read reports 3,981 pairs; publish the Workspace revision, then run a four-pair real-provider smoke with resume and fixed-read verification
- output_root: `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation`
- host: 145
- cuda_visible_devices: 0
- started_at: 2026-08-17T02:31:03+08:00
- workspace_revision: `df1a211`
- anydataset_revision: `9a6dac0`
- anytrain_revision: `204d05d`
- observed: the real-provider smoke committed four native validation pairs, fixed `load()` decoded all eight 24 kHz source/target waveforms with the expected shared Vivian/Ryan pair-cycle speakers, and 210 one-second telemetry samples measured a 19,916 MiB GPU-memory peak. The first restart reported `resumed=4`, committed a 64-pair fragment through row 68, and exited at its default bounded quantum. The revised full producer reports `resumed=68` with `max_new_samples=3981`, proving committed rows are not recomputed. After the canonical static/dynamic leaf symlinks were added, old and new directory, catalog, and producer-lock inodes matched; PID 741443 stayed live and the committed watermark advanced through row 2,116.
- task: Monitor the resumed producer through 64-row durable commits and final publication of all 3,981 validation pairs.
## P1: US WMT19 native Qwen validation speech

- id: workspace-us-wmt19-qwen-native-validation-speech
- priority: P1
- rationale: Run the native WMT19 validation Qwen-TTS producer on US dual A100 capacity with the vLLM-Omni runtime.
- state: running
- entry: `jobs/wmt19/qwen_tts/source_validation_speech.sh --device cuda:0 --device cuda:1`
- num_gpus: 2
- gpu: 2xA100-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: US MLP video-a100
- estimated_hours: 2
- monitor: MLP job detail, producer log, source-speech status, and `nvidia-smi`
- ready_gate: US wrapper and source hashes match the local submission revision; canonical US output root is writable; dual-A100 Pod created
- output_root: `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation`
- job_id: 63101
- pod_id: 14208190
- host: scl-c26-r9-svr01
- cuda_visible_devices: 0,1
- started_at: 2026-08-17T02:52:14+08:00
- workspace_revision: `80469b8`
- prior_attempt: job `63094` was cancelled after the pre-sync checkout lacked the validation wrapper
- task: Monitor init completion, producer logs, durable validation watermark, and final publication of all 3,981 pairs.

## P1: US WMT19 native Qwen validation BiCodec view

- id: workspace-us-wmt19-qwen-native-validation-bicodec
- priority: P1
- rationale: Materialize the BiCodec view over the completed native validation waveform store.
- state: running
- entry: `jobs/wmt19/qwen_tts/source_speech_tokenizer.sh bicodec --batch-size 24 --commit-samples 64`
- num_gpus: 1
- gpu: 1xA100-40GB
- job_id: 63185
- pod_id: 14208292
- host: scl-c26-r9-svr01
- output_root: `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/tokenizer/bicodec/validation`
- task: Monitor tokenizer coverage and durable publication of all 3,981 pairs.

## P1: US WMT19 filtered-train Qwen BiCodec view

- id: workspace-us-wmt19-filtered-train-bicodec
- priority: P1
- rationale: Materialize the shared BiCodec tokenizer view over the model-v2 accepted Qwen translation-speech training prefixes.
- state: blocked
- entry: `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0 --batch-size 24 --branch-samples 1024 --commit-samples 64`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: US MLP video-a100
- estimated_hours: 240; follows the growing filtered translation-speech prefixes
- monitor: MLP job detail, per-branch tokenizer status/logs, and `nvidia-smi`
- ready_gate: model-v2 accepted speech prefixes are readable; bicodec profile is published; output root is writable by the task and readable from the US development host
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/tokenizer/bicodec/train`
- job_id: 63391
- pod_id: 14208585
- host: scl-c26-r11-svr02
- started_at: 2026-08-17T21:13:38+08:00
- submitted_at: 2026-08-17T21:13:38+08:00
- prior_attempts: jobs 63388, 63389, and 63390 reached the init window before the retry interval was extended.
- observed: after the requested five-minute interval, job 63391 imported the runtime and reached `follow_many`, then failed while loading the upstream waveform materialization catalog with `ValueError: Materialization catalog dataset_id does not match.` Migration job 63385 also failed, so the canonical `waveform/train` path still points at the legacy store; repair the lineage/path before retrying BiCodec.
- task: Follow both filtered training branches with 64-row durable commits and verify the first readable BiCodec prefix on the development host.

## P1: US WMT19 native Qwen validation GLM4 view

- id: workspace-us-wmt19-qwen-native-validation-glm4
- priority: P1
- rationale: Materialize the GLM4 view over the completed native validation waveform store.
- state: running
- entry: `jobs/wmt19/qwen_tts/source_speech_tokenizer.sh glm4 --batch-size 16 --commit-samples 64`
- num_gpus: 1
- gpu: 1xA100-40GB
- job_id: 63186
- pod_id: 14208293
- host: scl-c26-r9-svr01
- output_root: `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/tokenizer/glm4/validation`
- task: Monitor tokenizer coverage and durable publication of all 3,981 pairs.

## P0: US Common Voice layout normalization

- id: workspace-us-common-voice-layout
- priority: P0
- rationale: US Common Voice is present in the fast datasets root but not below the public `datasets/common_voice` resource path.
- state: probe
- entry: `jobs/maintenance/relocate_common_voice_us.sh`
- num_gpus: 1
- gpu: A100-40GB
- min_vram_gb_per_gpu: 1
- preferred_hosts: US MLP video-a100
- estimated_hours: 0.1
- monitor: MLP relocation job `62457` completed on `scl-c26-r9-svr01`; targeted CUDA smoke job `62461` also completed successfully. Verify the US filesystem layout and run `CommonVoice(language="en", split="train").load()` before closing.
- ready_gate: source `cv-corpus-26.0-2026-06-12/{en,zh-CN}` exists, `datasets/common_voice` does not exist, and no Common Voice consumer is active
- output_root: `/zoomai/video/yin.zhu/datasets/common_voice/cv-corpus-26.0-2026-06-12`
- task: Confirm `datasets/common_voice/cv-corpus-26.0-2026-06-12/{en,zh-CN}` on the US checkout, then load the dataset through the workspace entry point.

## P1: US Common Voice zh-CN BiCodec view

- id: workspace-us-common-voice-zh-bicodec
- priority: P1
- rationale: Materialize the reusable Chinese Common Voice BiCodec view for downstream audio-token training.
- state: waiting
- entry: `jobs/common_voice/tokenizer/view.sh bicodec`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: 9
- preferred_hosts: US MLP video-a100
- estimated_hours: 10
- monitor: MLP job detail, tokenizer status, cost-sidecar progress, and `nvidia-smi`
- job: BiCodec submission `63675` failed before completion; deferred per current task scope
- ready_gate: US Common Voice zh-CN train root is readable; BiCodec profile is published; performance result 010 selects batch 24 with cost-aware planning
- output_root: `$STATIC_HOME/datasets/common_voice_tokenized/bicodec/zh-CN/train`
- task: Materialize the full zh-CN train BiCodec view with 1024-row durable commits.

## P1: US Common Voice zh-CN GLM4 view

- id: workspace-us-common-voice-zh-glm4
- priority: P1
- rationale: Materialize the reusable Chinese Common Voice GLM4 view for downstream audio-token training.
- state: running
- entry: `jobs/common_voice/tokenizer/view.sh glm4`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: 7
- preferred_hosts: US MLP video-a100
- estimated_hours: 7
- monitor: MLP job detail, tokenizer status, cost-sidecar progress, and `nvidia-smi`
- job: MLP `63683`, currently Running on `scl-c26-r9-svr02`; GLM4 venv now includes `soundfile` and the launch sets its torch library path
- ready_gate: US Common Voice zh-CN train root is readable; GLM4 profile is published; performance result 011 selects batch 32 with cost-aware planning
- output_root: `$STATIC_HOME/datasets/common_voice_tokenized/glm4/zh-CN/train`
- task: Materialize the full zh-CN train GLM4 view with 1024-row durable commits.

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
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/train`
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
- entry: `jobs/wmt19/qwen_tts/translation_speech.sh zh-en --qwen-lineage cycle_v3 --devices cuda:0 cuda:1 --batch-size 4 --fragment-samples 64 --num-workers 0 --write-workers 1 --write-prefetch 2`
- num_gpus: 2
- gpu: 2xRTX-4090-24GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 144
- estimated_hours: 350 for the currently visible prefix if sustained replica scaling holds; increases with the live upstream selection
- monitor: Fudan 144 PID 495050 on physical GPU1,2; `qwen-tts/zh-en-cycle-v3.log`, per-worker materializer logs, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; fixed/live reader revisions published; restart resumed without loss; two independent provider replicas loaded and committed the first 64-row prefix
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/zh-en/text_to_speech/qwen/cycle-v3/waveform/train`
- host: 144
- cuda_visible_devices: 1,2
- started_at: 2026-08-16T22:02:19+08:00
- workspace_revision: `9b57944`
- anydataset_revision: `9a6dac0`
- anytrain_revision: `ce9e81b`
- observed: after the staging migration and capacity cleanup, a controlled restart published the recovered dense prefix from 95,346 to 95,523 without recomputation. The prior single-replica producer reached a durable prefix of 98,724. The new-reader dual-replica probe resumed exactly there and completed staging through 99,876 without recomputation. Its 1,152-pair hot window sustained about 1.16 pair/s, about 1.9x the 0.6 pair/s single-replica provider rate; the live dense-prefix counter temporarily underreported this work while completed sparse fragments waited behind holes. Both cards used about 21-23 GiB and remained active despite recurring NFS waits.
- task: Monitor sustained dual-replica production and recurring upstream NFS waits; use staging completion and eventual catalog publication together when measuring throughput.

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
- monitor: Fudan 121 PID 3492774 on physical GPU2; `qwen-tts/en-zh-cycle-v3.log`, translation-speech status, and `nvidia-smi`
- ready_gate: shared vllm_omni profile and canonical model artifact published; fixed/live reader revisions published; filtered live-reader status and durable resume passed; results 019 and 020 verified the single-device direct path keeps payload and stable-identity reads batched
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/en-zh/text_to_speech/qwen/cycle-v3/waveform/train`
- host: 121
- cuda_visible_devices: 2
- started_at: 2026-08-16T21:35:07+08:00
- workspace_revision: `9b57944`
- anydataset_revision: `9a6dac0`
- anytrain_revision: `ce9e81b`
- observed: the prior long runner stopped on ENOSPC at row 27,136 and a bounded smoke committed row 27,137. After capacity cleanup, production advanced through 33,409; the controlled new-reader restart recovered one final completed old-process fragment, resumed at 33,473, and committed its first new 64-row fragment through 33,537 without recomputation. The hot provider remains about 0.6 pair/s.
- task: Monitor sustained en-zh production and recurring upstream NFS failures; preserve the current durable watermark when restarting.

## P1: WMT19 zh-en Qwen speech-quality audit

- id: workspace-wmt19-qwen-speech-quality-zh-en
- priority: P1
- rationale: Publish the length-bounded cycle-v3 zh-en speech-quality decision prefix so downstream training excludes pathological stretched speech.
- state: ready
- entry: `jobs/wmt19/translation/speech/audit.sh audit --branch zh-en --provider qwen --qwen-lineage cycle_v3 --samples 96099 --device cuda:0 --batch-size 16 --num-workers 1 --write-workers 1`
- num_gpus: 1
- gpu: shared 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: 121
- estimated_hours: 12
- monitor: no active process; current `workspace_generated_speech_quality_v1` status plus the obsolete `wmt19-translation-speech-quality-v1/zh-en-cycle-v3-e51d90c.log`
- ready_gate: result 022 verifies the dedicated 60-second/1.0-second-per-text-unit rule, independent cache identity, stable-ID rejection, and selection open; result 013 establishes batch 16, one reader, one writer, and 16.26 GB reserved memory on an RTX 4090 D
- output_root: `$ANYDATASET_HOME/cache/filters`
- previous_host: 121
- previous_cuda_visible_devices: 0
- stopped_at: 2026-08-17T18:41:49+08:00
- workspace_revision: `cf88158`
- anydataset_revision: `24ad146`
- anytrain_revision: `15967b6`
- observed: the obsolete WMT19-specific generation stopped at 1,096 decisions (830 accept, 266 reject); its log has no traceback, OOM, or ENOSPC and ends at a new 64-row window. Those rows cannot satisfy the generic rule. A bounded current-rule checkpoint-evaluation prerequisite published 136/96,099 decisions (106 accept, 30 reject); no full audit is active.
- task: Relaunch the fixed 96,099-row audit with the current generic rule, capture exit status as well as PID/log, then verify final counts and the quality-bound selection before resuming downstream training.

## P1: WMT19 en-zh Qwen speech-quality audit

- id: workspace-wmt19-qwen-speech-quality-en-zh
- priority: P1
- rationale: Publish the length-bounded cycle-v3 en-zh speech-quality decision prefix so downstream training uses the same dedicated quality contract as zh-en.
- state: ready
- entry: `jobs/wmt19/translation/speech/audit.sh audit --branch en-zh --provider qwen --qwen-lineage cycle_v3 --samples 28545 --device cuda:0 --batch-size 16 --num-workers 1 --write-workers 1`
- num_gpus: 1
- gpu: shared 1xA100-PCIE-40GB
- min_vram_gb_per_gpu: 20
- preferred_hosts: 121
- estimated_hours: 4
- monitor: no active process; current `workspace_generated_speech_quality_v1` status plus the obsolete `wmt19-translation-speech-quality-v1/en-zh-cycle-v3-e51d90c.log`
- ready_gate: result 022 verifies the dedicated rule and production runtime on zh-en; en-zh resolves the same rule/evaluator identity and has a readable 68,865-row waveform prefix; result 013 establishes the production execution defaults
- output_root: `$ANYDATASET_HOME/cache/filters`
- previous_host: 121
- previous_cuda_visible_devices: 1
- stopped_at: 2026-08-17T18:41:53+08:00
- workspace_revision: `cf88158`
- anydataset_revision: `24ad146`
- anytrain_revision: `15967b6`
- observed: the obsolete WMT19-specific generation stopped at 1,152 decisions (895 accept, 257 reject); its log has no traceback, OOM, or ENOSPC and only adds a multiprocessing semaphore cleanup warning. Those rows cannot satisfy the generic rule, whose current coverage remains 0/28,545; no full audit is active.
- task: Relaunch the fixed 28,545-row audit with the current generic rule, capture exit status as well as PID/log, then verify final counts and the quality-bound selection.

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
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/tokenizer/bicodec/train`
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
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/tokenizer/glm4/train`
- host: 144
- cuda_visible_devices: 5
- started_at: 2026-08-16T17:21:19+08:00
- workspace_revision: `8560b84`
- anydataset_revision: `28fd755`
- anytrain_revision: `204d05d`
- observed: the GPU5 follower advanced zh-en through row 2,049 and en-zh through at least row 1,409 without OOM. The current hot provider sustains about 2.5 pair/s with about 6.4 GiB board memory and recurring 64-row commits.
- task: Monitor the two-direction follower through backlog catch-up, verify en-zh progress after the first 1,024-row branch quantum, and retain 64-row durable commits for resume.

## P1: WMT19 bidirectional Qwen-speech LongCat view

- id: workspace-wmt19-qwen-speech-longcat
- priority: P1
- rationale: Materialize both growing translation-speech directions through one LongCat provider so downstream training can consume canonical semantic/acoustic tokens.
- state: running
- entry: `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh longcat --device cuda:0 --batch-size 4 --num-workers 8 --prefetch-factor 2 --branch-samples 1024 --commit-samples 64`
- num_gpus: 1
- gpu: shared 1xRTX-4090-24GB
- min_vram_gb_per_gpu: 20
- preferred_hosts: 144
- estimated_hours: 18 for the currently visible prefixes; increases with the growing Qwen speech stores
- monitor: Fudan 144 tmux pane PID 2718943 on physical GPU5; `wmt19-translation-speech-tokenizers/qwen-longcat-bidirectional-144-gpu5-a63dafb.log`, per-branch tokenizer status, and `nvidia-smi`
- ready_gate: LongCat profile verifier passed on 144 and 145; the extended provider startup budget loaded the full codec and the single process committed both zh-en and en-zh while sharing the existing GLM4 process
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/tokenizer/longcat/train`
- host: 144
- cuda_visible_devices: 5
- started_at: 2026-08-17T01:04:32+08:00
- workspace_revision: `a63dafb`
- anydataset_revision: `9a6dac0`
- anytrain_revision: `204d05d`
- observed: the follower resumed the two-row smoke, committed zh-en through row 1,026, rotated to en-zh, and reached 320 consumer-visible rows there without OOM. Provider throughput stabilized near 2.6 sample/s; GPU5 briefly reached about 22.2 GiB during initial prefetch and settled near 16.2 GiB including the colocated GLM4 process.
- task: Monitor sustained bidirectional backlog catch-up, 64-row durable commits, fair 1,024-row branch rotation, and the shared GPU5 memory margin.

## P1: WMT19 Qwen translation-speech physical directory cleanup

- state: waiting
- blocked_by: `workspace-wmt19-qwen-translation-speech-zh-en`, `workspace-wmt19-qwen-translation-speech-en-zh`, `workspace-wmt19-qwen-speech-quality-zh-en`, `workspace-wmt19-qwen-speech-quality-en-zh`, `workspace-wmt19-qwen-speech-bicodec`, `workspace-wmt19-qwen-speech-glm4`, and `workspace-wmt19-qwen-speech-longcat` must finish and release all old-path file descriptors and producer locks.
- scope: Canonical code now resolves lineage-first paths below each translation branch; exact static and dynamic leaves temporarily link to historical `wmt19/qwen_tts/machine_translation/...` stores while old-revision producers remain active.
- observed: 17 static and 16 dynamic canonical leaves were linked without moving old stores; all targets resolve, and sampled waveform/tokenizer static and staging directory inodes match their historical paths.
- task: After the blockers finish, verify no process or lock still uses the historical paths, move each physical store to its canonical lineage-first leaf, remove the transitional leaf symlink, and verify status/watermark continuity. Preserve unrelated Qwen speaker-grid paths and cross-NAS links.
## P1: US WMT19 validation Qwen translation

- id: workspace-us-wmt19-validation-translation
- priority: P1
- rationale: A complete bidirectional held-out validation split verifies the new US Qwen translation runtime independently from the long-running training store.
- state: queued
- entry: `jobs/wmt19/translation/qwen3_both.sh`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: 24
- preferred_hosts: US MLP video-a100
- estimated_hours: 2
- monitor: MLP task detail, both producer logs, and `nvidia-smi`.
- ready_gate: the production `qwen_translation` profile and pinned local Qwen3-0.6B snapshot are verified on US shared storage.
- output_root: `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/validation`
- job_id: 62525
- submitted_at: 2026-08-14T17:37:36+08:00
- prior_attempts: 62501 failed before producer startup because the concurrent wrapper forwarded its branch name twice; 62504 failed because raw WMT19 has no `test` split; 62508 exposed an offline artifact-materialization failure now fixed by resolving the cached snapshot before copying it into the workspace artifact staging directory; 62518 reached model loading but failed because `accelerate` was absent from the runtime, fixed by the successful environment update in job 62521.
- task: Concurrently produce the `zh-en` and `en-zh` WMT19 validation branches on one A100, then inspect durable status and fixed reads.

## P1: WMT19 translation speech quality audit

- id: workspace-wmt19-translation-speech-quality-audit
- priority: P1
- rationale: The two formal launch-time-default Qwen speech branches now expose more than 1,000 committed pairs, so ASR and MOS distributions can gate downstream filtering before codec consumption expands.
- state: probe
- entry: `jobs/wmt19/translation/speech/audit.sh audit --branch both --provider qwen --qwen-lineage cycle_v1 --samples 1000`
- num_gpus: 1
- gpu: 1x4090-24GB
- min_vram_gb_per_gpu: 17
- preferred_hosts: 144,145
- estimated_hours: 0.5
- monitor: per-branch AnyDataset filter progress, generated summary JSON, and `nvidia-smi`
- ready_gate: local Ruff, BasedPyright, shell syntax, and the full 594-test suite pass; the formal cycle-speaker v1 prefixes contain 3,290 zh-en and 2,162 en-zh model-v2-selected pairs; result 013 validates true SpeechQuality/Whisper batching through batch 16 on RTX 4090 D; AnyTrain `0517640`, AnyDataset `905a553`, and Workspace `99efd44` are published
- output_root: `$DYNAMIC_HOME/debug/wmt19-translation-speech-audit-v1`
- observed: Result 013 recommends batch 16, one reader worker and one writer on a 24 GB card. On the matched 32-pair/726-audio-second range, batch 8 reached 1.814 pair/s and batch 16 reached 2.450 pair/s; batch 32 OOMed. Batch 16 reserved 16.26 GB Torch memory. Active GPU telemetry averaged 55.7% SM for the batch-8/16 run. No FlashAttention2 was used.
- task: Audit the first 1,000 model-v2-selected pairs in each formal v1 branch on a 24 GB card and summarize labels, flags, WER/chrF/BLEU, UTMOS, and duration distributions.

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

## P1: Common Voice speech-quality performance analysis

- id: workspace-common-voice-speech-quality-performance
- priority: P1
- rationale: Validate the pinned 4-seconds-per-text-unit speech gate on Common Voice before publishing a full training-set decision catalog.
- state: probe
- entry: jobs/common_voice/speech_quality_performance.sh
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: unknown
- preferred_hosts: US MLP video-a100
- estimated_hours: 1
- monitor: per-batch JSON reports, GPU telemetry CSV, MLP task detail and launcher log
- ready_gate: Common Voice train root is readable on the task node; pinned Whisper/UTMOS artifacts are locally available; batch sweep completes without an unclassified runtime failure
- output_root: `$DYNAMIC_HOME/debug/common-voice-speech-quality-performance`
- task: Run the isolated batch sweep on one US A100, report samples/s, valid audio seconds/s, label counts, peak memory and GPU utilization, then select the production batch size for the full train filter.

## P1: US UniST LongCat materialization

- id: workspace-us-unist-longcat
- priority: P1
- rationale: Materialize the reusable LongCat audio-token view from the prepared UniST BiCodec source for downstream speech-translation consumers.
- state: probe
- entry: `jobs/unist/longcat.sh --split train --commit-samples 64`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: unknown
- preferred_hosts: US MLP video-a100
- estimated_hours: 1461 (linear extrapolation; not production-ready)
- monitor: MLP job detail, materializer progress/status, output manifest, and `nvidia-smi`
- ready_gate: scheduler worker reuses the ready UniST AnyDataset cache; BiCodec and LongCat artifacts are locally ready; one real probe records peak VRAM and throughput; US code is verified at the task checkout (this probe used the explicitly authorized direct local overwrite)
- output_root: `$STATIC_HOME/datasets/unist_tokenized/longcat/train`
- job_id: 64253
- submitted_at: 2026-08-19T11:27:45+08:00
- observed: Pod `14209868` on `scl-c26-r12-svr01` succeeded for 1024 samples in 272.19s: 3.762 samples/s, 11,721.68 valid audio seconds, 43.064 valid audio seconds/s, 586,084 semantic tokens, and 2,153.19 semantic tokens/s. Peak VRAM was 6,331 MiB on A100-40GB; peak GPU utilization 75%, mean 6.504%. The materializer provider averaged about 6.8 samples/s while reader throughput was about 1,097 samples/s, so the bottleneck is GPU-side per-sample BiCodec/LongCat work and/or serialization; linear full-dataset extrapolation is about 60.9 days.
- task: Keep state at probe; optimize batching/parallelism before any full materialization submission. Earlier failures (64227 provider declaration, 64240/64246 non-empty probe output roots) were workflow/configuration issues, not CUDA or node-health evidence.

## P2: US UniST test split cache

- id: workspace-us-unist-test-split-cache
- priority: P2
- rationale: 保留官方 held-out test split，解锁 UniST 后续最终评测；当前美国缓存已确认过旧的 dev 文件，但没有确认 test split 已落地。
- state: ready
- entry: `jobs/unist/read_unist.sh --split test`
- gpu: none
- preferred_hosts: US development/task node
- estimated_hours: 1
- monitor: launcher log, `DATASET_SPEC`/`DATASET_LEN`/`SAMPLE_KEYS`, AnyDataset cache manifest, Hugging Face snapshot files, and available disk space
- ready_gate: US checkout uses the current AnyDataset UniST split contract (`train`/`validation`/`test`); `ANYDATASET_HOME` and Hugging Face cache roots are writable; the test split can be opened without an offline-cache miss
- output_root: `$STATIC_HOME/anydataset/cache/sources`
- task: Parameterized from the existing UniST read/download entry, run `--split test`, verify row count and one canonical sample, then record the cache revision and file coverage. Do not materialize LongCat for this task.
