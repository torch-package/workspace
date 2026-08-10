# WMT19 Translation Speech Filter Performance

## Outcome

True cross-sample batching removes the serialized Whisper bottleneck. On one
otherwise idle Fudan `145` RTX 4090 D, the matched 32-pair probe improved from
`1.814 pair/s` at batch 8 to `2.450 pair/s` at batch 16. Batch 16 processed
`55.59` valid audio seconds/s and reserved 16.26 GB of Torch memory. Batch 32
OOMed on the 24 GB card.

Use these production parameters for the two 1,000-pair audits:

```text
batch_size=16
num_workers=1
write_workers=1
commit_samples=64
device=cuda:0
```

One reader worker is sufficient to overlap Opus decode with inference. It is a
DataLoader-only process and does not construct another GPU predicate. Direct
reading sustained about 21 pair/s, approximately 7.6x the batch-16 evaluator
rate. More reader workers are not the primary performance lever.

The hot-path projection for 2,000 pairs is about 13.6 minutes. Budget 30
minutes for model setup, decision writes and duration-distribution variance.
This replaces the pre-batching recommendation of batch 1 and a two-hour launch
budget.

## Published Shape Fix

AnyTrain `0517640` publishes the UTMOS grouping fix: it uses `torch.cat` on
`[1,T]` clips so the backend receives its required `[B,T]` input. The focused
equal-length and end-to-end speech batch tests pass with that revision.

The remote benchmark used parent revision `5e5b61d` and injected the exact
shape correction in-process. Production must use AnyTrain `0517640` or newer.
No historical AnyDataset or Workspace revision was used.

## Workload and Method

The performance probe used:

- Fudan `145`, physical GPU6, NVIDIA GeForce RTX 4090 D (24,564 MiB);
- Workspace `fbbff80`, AnyDataset `8782e1e`, AnyTrain `5e5b61d`;
- Python 3.12.12 and Torch `2.9.0+cu129`;
- pinned Whisper `large-v3` and
  `tarepan/SpeechMOS:v1.2.0:utmos22_strong`;
- the latest readable Qwen random-speaker store, with 96 committed `zh-en`
  pairs at measurement time;
- source and target waveform roles flattened into one evaluator batch;
- no Qwen model and no FlashAttention2.

The primary sweep fixed indexes 0-15: 16 pairs, 32 waveforms and 386.48 valid
audio seconds. The matched capacity sweep fixed indexes 0-31: 32 pairs, 64
waveforms and 726.0 valid audio seconds. CUDA synchronization brackets each
evaluator interval. Reader time includes waveform load/decode and assembly;
valid audio throughput excludes Whisper padding.

This probe measures the decoded reader plus quality-predicate hot path. It does
not include the final model-v2 decision selection or AnyDataset partition
publication because the latest filter identity has no compatible generation
for the historical formal-v1 selection. The production job still needs one
end-to-end report after the compatible revisions are published.

## Batch Sweep

The first sweep used the same 16 pairs for every batch point. A pair batch
contains two waveform roles, so Whisper's actual audio batch is twice the pair
batch size.

| Run | Pair batch | Whisper audio batch | Wall s | Pair/s | Audio s/s | Reader s | Evaluator s | Torch reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch1-a | 1 | 2 | 28.98 | 0.552 | 13.33 | 1.15 | 27.83 | 7.76 GB |
| batch2 | 2 | 4 | 18.72 | 0.855 | 20.64 | 0.86 | 17.86 | 8.40 GB |
| batch4 | 4 | 8 | 12.34 | 1.297 | 31.33 | 0.84 | 11.50 | 9.44 GB |
| batch8 | 8 | 16 | 7.91 | 2.022 | 48.85 | 0.85 | 7.07 | 11.57 GB |
| batch1-b | 1 | 2 | 28.62 | 0.559 | 13.50 | 0.84 | 27.78 | 7.88 GB |

The two batch-1 results agree within 1.3%, while batch 8 is 3.62x faster than
their mean. All runs produced the same 14 accept / 2 reject decisions and the
same flags, so batching did not change the observed rule output.

## Matched Batch 8/16

The matched 32-pair comparison establishes the production choice:

| Pair batch | Whisper audio batch | Wall s | Pair/s | Audio s/s | Reader share | Torch allocated | Torch reserved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 16 | 17.64 | 1.814 | 41.15 | 9.5% | 11.31 GB | 11.79 GB |
| 16 | 32 | 13.06 | 2.450 | 55.59 | 11.7% | 15.75 GB | 16.26 GB |

Batch 16 is 35.1% faster than batch 8 on identical audio. It leaves roughly 8
GB of board-memory capacity and is the recommended 24 GB setting.

A separate batch-32 attempt on the same 32 pairs OOMed before completing a
predicate call. It reached 24.18 GB allocated and 24.72 GB reserved while
trying to allocate another 128 MiB. Batch 32 is not a usable 24 GB setting;
the AnyDataset OOM splitter remains a recovery mechanism, not a production
batch recommendation.

## GPU Telemetry

One-second `nvidia-smi dmon` telemetry for the matched batch-8/16 run reported:

```text
active samples:       33
average SM:           55.7%
average memory util:  32.4%
average power:        176.2 W
maximum SM:           100%
maximum memory util:  49%
maximum framebuffer:  15,963 MiB
```

The larger batch materially raises GPU occupancy compared with the old scalar
baseline (27.6% average SM). The capacity run, which also included the batch-32
OOM attempt, averaged 53.0% SM and peaked at 24,027 MiB framebuffer usage.

MFU is not reported. This is composite Whisper/UTMOS inference and there is no
validated variable-decode FLOP model; wall throughput, valid-audio throughput,
GPU utilization and memory are the applicable efficiency measures.

## Historical Baseline

Before `SpeechQuality.call_batch()` delegated to evaluator batching, batch
1/4/8 all ran at about `0.346 pair/s` and `8.49` valid audio seconds/s on the
same 4090 D. Evaluator time was flat because every waveform was evaluated
serially. The current batch-16 matched result is about 7.1x that pair rate.

The historical RTX 2080 Ti result (`0.187 pair/s`, 10.43 GB reserved) remains a
scalar compatibility measurement only. It does not establish a safe batch-16
configuration on an 11 GB card. The production default now requires at least a
17 GB device and should use a clean 24 GB GPU.

## Evidence

- latest 16-pair sweep and two-pair smoke:
  `$DYNAMIC_HOME/debug/wmt19-translation-speech-filter-performance-latest/20260811-latest-145-gpu6.json`;
- matched 32-pair batch-8/16 report and telemetry:
  `$DYNAMIC_HOME/debug/wmt19-translation-speech-filter-performance-latest/20260811-latest-bs8-bs16-145-gpu6.{json,dmon}`;
- batch-16/32 capacity report and telemetry:
  `$DYNAMIC_HOME/debug/wmt19-translation-speech-filter-performance-latest/20260811-latest-capacity-145-gpu6.{json,dmon}`;
- historical scalar 4090 D report and telemetry:
  `$DYNAMIC_HOME/debug/wmt19-translation-speech-filter-performance/20260810T143928Z-145-gpu6.{json,dmon}`;
- historical scalar RTX 2080 Ti report:
  `$DYNAMIC_HOME/debug/wmt19-translation-speech-filter-performance/20260810T143928Z-122-gpu5.json`.
