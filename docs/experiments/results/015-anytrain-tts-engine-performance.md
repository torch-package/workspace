# AnyTrain TTS Engine Performance

## Outcome

AnyTrain now owns the reusable inference-engine selection for CosyVoice,
Qwen3-TTS and MOSS-TTS. Workspace only owns the location-neutral benchmark
workflow and Fudan deployment recommendations. The measured production
starting points are:

- CosyVoice3 on RTX 4090 D: embedded vLLM, TensorRT fp16 acoustic decoding and
  concurrency 4. TensorRT doubled matched steady request throughput from
  `1.0923` to `2.1948 sample/s` (`2.009x`) and raised audio realtime from
  `4.997x` to `10.392x`. Peak board memory increased from 9,445 to 14,569 MiB.
- Qwen3-TTS CustomVoice on RTX 4090: vLLM-Omni 0.26,
  `gpu_memory_utilization=0.45` and concurrency 4. It reached `4.2493 sample/s`,
  `18.399x` audio realtime and 17,953 MiB peak memory. This is `12.75x` the
  observed PyTorch batch-4 request throughput across the two production
  runtime stacks; it is not an isolated vLLM-only speedup measurement.
- Qwen3-TTS CustomVoice on A100 40GB: the same vLLM-Omni c4 configuration
  completed with `3.3703 sample/s`, `14.627x` audio realtime and 25,933 MiB
  peak memory. Cold load was `559.974 s`; the run used a 1,200-second Omni
  initialization timeout because the default 600 seconds was insufficient.
- MOSS-TTS v1.5 does not fit the vLLM-Omni 0.26 default deploy config on a
  24 GB RTX 4090 or 40 GB A100. On A100, stage 0 reserved 33.69 GiB and stage 1
  reached 5.77 GiB before a further 20 MiB allocation OOMed. The package's
  low-memory deploy configuration lowers stage-0 utilization from 0.85 to 0.60
  and crosses the 40 GB memory boundary, but the run is blocked by an upstream
  codec weight mapping defect: only 1,600 of 1,606 tokenizer tensors load.

## Compact Summary

The following table keeps only the main steady-throughput point for each
backend/configuration. Results are offline, non-streaming measurements; do not
compare them as a controlled same-runtime hardware benchmark.

| Backend | Hardware | Engine/config | Concurrency | Sample/s | Audio realtime | Peak MiB | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-TTS | RTX 4090 | vLLM-Omni 0.26 | 4 | 4.2493 | 18.399x | 17,953 | recommended |
| Qwen3-TTS | A100 40GB | vLLM-Omni 0.26 | 4 | 3.3703 | 14.627x | 25,933 | verified |
| CosyVoice3 | RTX 4090 D | vLLM + Torch fp16 | 4 | 1.0923 | 4.997x | 9,445 | baseline |
| CosyVoice3 | RTX 4090 D | vLLM + TensorRT fp16 | 4 | 2.1948 | 10.392x | 14,569 | recommended |
| MOSS-TTS v1.5 | A100 40GB | vLLM-Omni low-memory | — | — | — | 33,674 | blocked upstream |

The benchmark uses an offline, non-streaming API. `first completed request`
includes complete waveform generation and must not be interpreted as TTFA.
Streaming latency needs a separate event-level benchmark.

## Workload And Runtime

Every successful point used the same eight fixed English/Chinese texts. The
entry measures model load, one completed request, one warmup batch and two
steady batches unless noted otherwise. Board telemetry comes from
`nvidia-smi`, so spawned vLLM engine-core and vLLM-Omni stage processes are
included. Request throughput is the primary metric because sampled audio
duration varies between runs; audio realtime is supporting evidence.

Source revisions:

- Workspace: `d2c5680c8725195d62d7730011f5d595cfe980ba`;
- AnyTrain: `5e37e51b55422048b48062ff5baa48b6852bd1c1`;
- vLLM-Omni runtime: vLLM `0.26.0`, vLLM-Omni `0.26.0`, Torch
  `2.11.0+cu130`, Transformers `5.15.0`;
- CosyVoice runtime: vLLM `0.11.0`, Torch `2.8.0+cu128`, Transformers
  `4.57.1`, TensorRT `10.13.3.9`.

Qwen and CosyVoice ran on independent RTX 4090/4090 D processes. MOSS ran on
Fudan `121 / GPU2`, an A100-PCIE-40GB. Models were copied to host-local storage
or tmpfs before timing after the shared `/mnt/pami*` filesystem caused
multi-minute page-fault stalls. This keeps storage contention out of engine
feasibility and steady-throughput conclusions.

## Qwen3-TTS

The Qwen sweep used CustomVoice, max 256 generated tokens and a fixed
`gpu_memory_utilization=0.45`. vLLM-Omni stage subprocesses require the runtime
`bin` directory on `PATH`; invoking only its absolute Python is insufficient
because a stage needs the matching `ninja` executable.

| Hardware | Engine | Concurrency | Load s | First complete s | Sample/s | Audio realtime | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | PyTorch | batch 4 | 59.357 | 18.151 | 0.3332 | 1.433x | 5,430 |
| RTX 4090 | vLLM-Omni | 1 | 76.971 | 0.888 | 2.0779 | 6.483x | 17,259 |
| RTX 4090 | vLLM-Omni | 2 | 72.529 | 0.902 | 2.4882 | 10.649x | 17,259 |
| RTX 4090 | vLLM-Omni | 4 | 76.487 | 0.857 | 4.2493 | 18.399x | 17,953 |
| RTX 4090 | vLLM-Omni | 8 | 67.448 | 0.860 | 4.6875 | 24.797x | 19,245 |
| A100 40GB | vLLM-Omni | 4 | 559.974 | 2.284 | 3.3703 | 14.627x | 25,933 |

The large c4/PyTorch ratio is supported by comparable completed work rather
than truncated output: both measured eight requests, producing 34.64 and 34.40
audio seconds respectively, while taking 1.883 and 24.013 seconds. The
result is nevertheless an end-to-end deployment comparison, not a controlled
engine-only A/B. PyTorch used Torch 2.9, Transformers 4.57.3 and CUDA 12.9;
vLLM-Omni used Torch 2.11, Transformers 5.15 and CUDA 13.0 on another RTX 4090.
Only two steady batches were measured, and sampling defaults, generated token
counts and audio quality were not fully matched. Treat `12.75x` as the observed
gain for these pinned stacks; a same-card, same-runtime, quality-gated repeat is
required before attributing the full ratio to vLLM-Omni itself.

Concurrency 4 is the production sweet spot. Concurrency 8 adds only 10.3%
request throughput while consuming another 1,292 MiB, so it is useful only
when the last 10% capacity matters more than memory headroom. A trial with
`gpu_memory_utilization=0.85` OOMed when the Code2Wav stage initialized and
peaked at 24,047 MiB; do not carry ordinary single-stage vLLM utilization
defaults into this two-stage pipeline.

## CosyVoice3

The matched comparison ran on Fudan `145 / GPU6,7`, one independent process
per card. Both points used embedded vLLM, fp16, concurrency/batch 4, the same
local model copy, reference audio and prompt text. Only the acoustic engine
changed.

| Acoustic engine | Load s | First complete s | Sample/s | Audio realtime | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torch fp16 | 110.656 | 2.747 | 1.0923 | 4.997x | 9,445 |
| TensorRT fp16 | 218.033 | 2.824 | 2.1948 | 10.392x | 14,569 |

TensorRT provided `2.009x` request throughput and `2.080x` audio realtime.
First-request time after loading was effectively unchanged; the benefit is in
concurrent acoustic decoding. The first TensorRT load compiled the 1.3 GB ONNX
estimator into a 667 MB plan in 85.9 seconds. Keep that plan with the model and
reuse it: rebuilding on each worker launch erases the gain for short jobs. Do
not let multiple workers concurrently build the same plan file.

Both matched points logged ONNX Runtime falling back from CUDA because
`libcudnn_adv.so.9` was not on `LD_LIBRARY_PATH`; reference-audio feature
extraction was therefore held to the same fallback on both sides. A future
CUDA-ONNX repeat may improve both points but does not invalidate the isolated
Torch-versus-TensorRT acoustic comparison.

## MOSS-TTS v1.5

The official `moss_tts.yaml` assigns stage 0/1 utilization `0.85/0.12`. On a
24 GB RTX 4090, stage 0 reached about 20.6 GB and stage 1 OOMed during codec
initialization. On an A100 40GB with the checkpoint in tmpfs, stage 0 loaded
16.33 GiB of weights and reserved 16.53 GiB of KV cache. Stage 1 then OOMed
while constructing the MOSS Audio Tokenizer:

| Device/config | Stage-0 board | Failure point | Result |
| --- | ---: | --- | --- |
| RTX 4090 24GB, default | about 20.6 GB | stage-1 codec allocation | OOM |
| A100 40GB, default 0.85/0.12 | 34,517 MiB | 20 MiB allocation with 5.38 MiB free | OOM |
| A100 40GB, low-memory 0.60/0.12 | 33,674 MiB | codec map missing 6 tensors (`1600/1606`) | blocked upstream |

The first shared-filesystem A100 attempt also hit vLLM-Omni's 600-second
orchestrator timeout because stage 0 spent about eight minutes in page faults.
With the model in tmpfs the same stage loaded four weight shards in 5.65
seconds. Treat local model staging and `init_timeout`/`stage_init_timeout`
overrides as cold-start reliability controls, not inference acceleration.

The low-memory config still provides 48,608 stage-0 KV tokens, equivalent to
11.87 requests at the configured 4,096-token maximum, so lowering utilization
does not constrain the intended concurrency range. It also forces eager codec
execution and disables FlashInfer autotuning to reduce stage-1 transient
memory. Stage 1 reached about 33.7 GB on the board, then failed the upstream
MOSS Audio Tokenizer completeness check with `loaded=1600/1606`, six missing
projection/input tensors and no shape mismatches. No c2/c4 throughput sweep was
started: MOSS vLLM-Omni is not production-ready until the adapter or upstream
runtime resolves that mapping and a c1 audio smoke succeeds.

## Evidence

Structured reports and logs are under
`$DYNAMIC_HOME/debug/anytrain/tts-performance`:

- Qwen: `qwen/omni-c{1,2,4,8}-t256-u045-20260813` and
  `qwen/torch-bs4-t256-20260813-d` on Fudan `144`;
- CosyVoice: `cosyvoice/vllm-{torch,trt}-fp16-c4-20260813-b` on Fudan `145`;
- MOSS default failures: `moss/omni-smoke-c1-t128-default-20260813-b.log` and
  `moss/omni-a100-shm-c1-t128-20260813-a.log`;
- MOSS low-memory point:
  `moss/omni-a100-shm-lowmem-offline-c1-t128-20260813-a.log` on Fudan `121`;
  it records the 40 GB low-memory boundary and the six missing codec tensors.

The benchmark reports sample WAVs only for successful points. Large audio,
telemetry and model/plan artifacts stay outside Git.
