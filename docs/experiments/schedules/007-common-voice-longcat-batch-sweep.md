# Common Voice LongCat Batch Sweep

## Objective

Choose a production batch cap for Common Voice LongCat materialization on a
24 GB RTX 3090 without treating the low-memory batch-8 lifecycle probe as the
production memory requirement. Verify high-batch restart behavior, measure
independent two-GPU scaling, and check that the existing canonical snapshot is
readable from other Fudan hosts.

## Environment

- Host: Fudan `125`, using currently idle RTX 3090 devices only.
- Runtime: `/mnt/pami202/zhuyin/dynamic/envs/py312-cu129/venv`.
- Workspace: `48cded39f5f82ea266b511d978818bc9066169a1`.
- AnyDataset: `103dfc3e5fdb983129d69906797ffa9d46b207c7`.
- AnyTrain: `29dc07349de94c6a62e631906edad0bc1adbfa97`.
- Cache: explicit `HF_HOME=/mnt/pami202/zhuyin/huggingface`.
- Output: isolated
  `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808`; the
  canonical store remains read-only.

## Method

1. Sweep one-device batch sizes from 8 through 16,384 with commit size 64,
   reader workers 0, and writer workers 1.
2. Record AnyDataset reader, provider, writer, OOM, queue, and wall-clock
   summaries together with one-second `nvidia-smi` telemetry and process RSS.
3. Restart the batch-4096 staging identity with a target prefix of 8,192 and
   require exactly 4,096 samples to be resumed.
4. Run two independent batch-2048 materializers concurrently on devices 0 and
   1, each with a disjoint 1,664-sample range.
5. Push one isolated batch beyond the measured 24 GB operating point to look
   for the shared OOM-split event. Stop the probe if host I/O stalls before it
   reaches the provider boundary.
6. From hosts `125`, `144`, and `145`, call canonical `status()` and load the
   published prefix without modifying it.

## Acceptance

- A batch cap is selected with explicit GPU-memory and host-memory evidence.
- High-batch restart reports both resumed and newly processed counts.
- Reader, provider, writer, queue, and OOM costs are distinguishable in the
  shared AnyDataset events.
- Cross-host readers see the same published sample count and schema.
- No process belonging to another user is stopped or preempted.

## Interpretation Boundary

This experiment treats the tokenizer as an opaque provider. It uses only the
AnyDataset boundary events, process telemetry, and published dataset behavior;
the optional AnyTrain trace is an explicit encode-boundary diagnostic and does
not inspect model-layer algorithms or token values. A one-device batch sweep
does not replace a production-shaped six-device run when all six devices become
available.
