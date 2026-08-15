# WMT19 Qwen vLLM-Omni Production Path

## Outcome

Qwen `cycle_v3` passed the real WMT19 selected-input production path on a
24 GB RTX 4090 and is now the canonical translation-speech lineage. Two
independent process launches committed consecutive 4-pair fragments. The
second successful launch resumed at row 4 and advanced the same store to row
8 without overwriting the first fragment.

All 16 source/target files decoded as 48 kHz mono Opus. Generated durations
ranged from 2.813 to 20.333 seconds. The production provider did not set
`max_new_tokens`; `--max-new-samples 4` bounded only the number of dataset
pairs written by each probe.

## Runtime And Data

- date: 2026-08-15;
- host/device: Fudan `144`, physical GPU1, RTX 4090 24 GB;
- deployed Workspace feature revision: `781e9aa10a069c7e050f288a97137135e89552ca`;
- default-promotion revision: `690c5fc`;
- AnyDataset: `11be2e572a42660674d1373cbe97c20776211f8e`;
- AnyTrain: `ce9e81beaffc57ff2a5f18cc913b52991ff5e199`;
- runtime: Python 3.12.13, Torch/TorchAudio 2.11.0, CUDA 13.0,
  Transformers 5.15.0, vLLM/vLLM-Omni 0.26.0;
- engine: vLLM-Omni transformer plus Qwen Code2Wav stage, concurrency 4,
  pair batch 4, `gpu_memory_utilization=0.45`;
- model artifact:
  `/mnt/pami202/zhuyin/models/qwen3-tts-customvoice/0c0e3051f131929182e2c023b9537f8b1c68adfe`;
- isolated output:
  `/mnt/pami202/zhuyin/dynamic/debug/wmt19-qwen-vllm-production-probe`.
- canonical output:
  `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1/train`.

The shared profile index resolves `vllm_omni` directly to
`/mnt/pami201/zhuyin/dynamic/envs/py312-cu130-vllm-omni/conda`. Its production
manifest and final `pip check` passed before the probe. The existing PyTorch
`cycle_v2` producer on physical GPU5 remained live throughout validation.

## Measurements

| Run | Store before -> after | Total process | Provider stage | Pair throughput | Generated audio | Audio realtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 0 -> 4 | 465.63 s | 7.77 s | 0.515 pair/s | 102.824 s | 13.23x |
| Cached resume | 4 -> 8 | 178.76 s | 6.60 s | 0.606 pair/s | 88.184 s | 13.36x |

The first stage-0 engine initialization took 233.24 seconds, including the
initial compile and graph warmup. With the compile cache populated, stage-0
initialization fell to 20.49 seconds. This makes a long-lived producer the
correct deployment shape; repeatedly launching a bounded process would hide
steady throughput behind engine startup.

The observed request rate is intentionally lower than result 015's fixed
256-token benchmark because these real rows were not generation-limited and
produced up to 20.3 seconds per side. Across both successful batches, the
provider generated 191.008 audio seconds in 14.37 seconds.

The bounded probe sampled 11,759 MiB during stage-0 initialization and both
two-stage runs completed without OOM. The canonical long runner later reached
22,304 MiB while sustaining generation, leaving about 2.2 GiB on the 24,564 MiB
board. This is the production capacity observation; do not co-locate another
GPU workload or raise concurrency without a new peak-memory measurement.

## Durability And Resume

The committed catalog contains exactly two ready segments:

- `00000000-000000000000-000000000004`;
- `00000001-000000000004-000000000008`.

It records dataset ID `wmt19-qwen-translation-speech-v4:zh-en` and provider ID
`qwen-translation-speech-v3:90dde13f3cd70d9c85120fdb0e84d0947e0622704931722994ea32d43ba5e7ba`.
The second successful process reported `resumed=4`, wrote indexes 4 through 7,
and published a separate ready segment. Both source and target Opus shards
contained four files with aligned absolute sample indexes.

One intervening resume attempt failed before generation when an online filter
decision catalog returned NFS `OSError 116: Stale file handle` during a
concurrent catalog replacement. It left the speech catalog at four rows with
no partial segment. A fresh process retried the same boundary successfully.
This is a transient shared-filesystem reader risk, not a vLLM failure; a
repeated failure would require a separately reviewed AnyDataset read-retry
change.

## Production Rollout

The canonical long runner started on Fudan `144 / GPU1` with explicit
`--qwen-lineage cycle_v3`, pair batch 4 and 64-pair fragments. It reused the
eight identity-matching staged probe rows, published them as the first
canonical segment, then generated and committed a complete 64-pair segment for
72 durable rows. Steady provider batches ran at about `0.7 pair/s`, with recent
4-pair batches taking 2.94 to 7.26 seconds.

The previous PyTorch `cycle_v2` producer was stopped after the vLLM canonical
prefix was live. Its store remains intact at 584 durable rows, its producer
lock was released, and physical GPU5 returned to idle. The vLLM runner remains
detached under PID `3674764`; its log is
`$DYNAMIC_HOME/logs/anydataset/wmt19-machine-translation-qwen3-0.6b-train/qwen-tts/zh-en-cycle-v3.log`.

The promotion commit was pushed successfully. Fudan's GitHub HTTPS fetch timed
out during rollout, so the active process uses the already deployed feature
revision and selects `cycle_v3` explicitly. The shared checkout can fast-forward
to `690c5fc` when GitHub connectivity returns without changing the active
process or store identity.

## Decision

Promote `cycle_v3` to the resource and job-wrapper default. Retain PyTorch
`cycle_v2` as an explicit rollback lineage with its existing physical store.
The wrappers continue to select `vllm_omni` or `qwen_torch` before sourcing
`jobs/env.sh`, so no process activates one profile and repairs it into another.

The canonical long runner uses one full-model replica on one GPU, pair batch 4
and 64-pair durable fragments. Additional GPUs should use
AnyDataset's one-replica-per-device mode; vLLM-Omni `deploy_config` remains the
separate contract for splitting one model instance across devices.

## Validation

Before promotion, the complete Workspace suite passed with 659 tests. After
the default change, its 105 directly affected tests passed; Ruff, BasedPyright,
shell syntax and diff checks had zero findings. A complete rerun reached 656
passes and four failures in pre-existing dynamic-filter/fixed-read paths where
the checked-out AnyDataset `BoundFilterPipeline.project()` now requires a
`lineage` argument. That shared API mismatch is outside this engine promotion
and remains a separately reviewed integration issue.

The production probe added eight durable pairs, decoded every Opus output with
`ffprobe`, and verified restart from the committed row-4 boundary.

Large audio, model, compile-cache and runtime artifacts remain outside Git.
