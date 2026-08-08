# S2ST factory process scaling

## Scope

This probe verifies that one S2ST factory uses an independent process and a
disjoint physical snapshot partition for every visible GPU. It also compares
`num_workers=0` and `num_workers=2` after moving upstream reads to physical
stores.

- Date: 2026-08-08
- Host: Fudan `121`, four shared NVIDIA A100-PCIE-40GB GPUs
- Workspace commits: `de97ab8`, followed by finalization fix `f9c7917`
- Runtime: `/mnt/pami202/zhuyin/dynamic/envs/py312-cu129/venv/bin/python`
- Probe root: `/mnt/pami202/zhuyin/dynamic/debug/s2st-process-workers-de97ab8`
- Source: default-filtered WMT19 `train[:64]`, 55 available rows per declared
  slot, 32 admitted source families and 32 generated pairs
- Translation: Qwen3 0.6B, `batch_size=8`
- TTS: Qwen3 CustomVoice 1.7B, `max_new_tokens=96`, `temperature=0.7`
- Placement: translation on one GPU; TTS on GPUs `0,1,2`

All four GPUs already hosted unrelated jobs. GPU3 remained at about 100% SM
utilization, so it was used only for the overlapping translation recovery.
The TTS comparison used the same three physical GPUs, but another job increased
GPU1 occupancy during the `num_workers=2` run. Results are suitable for checking
process scaling and large worker-count effects, not fine-grained kernel tuning.

## Four-GPU isolation

The `num_workers=0` TTS factory on GPUs `0,1,2` and the `num_workers=2`
translation factory on GPU3 ran concurrently. Process inspection showed one
factory parent plus one spawned model process for each assigned GPU. The TTS
workers received `11`, `11` and `10` rows; no worker shared an iterator or model
with another GPU.

The old thread implementation did not scale:

| Implementation | TTS GPUs | Stage seconds | Pair/s |
| --- | ---: | ---: | ---: |
| old threads | 2 | 875.60 | 0.03655 |
| old threads | 3 | 850.17 | 0.03764 |
| independent processes | 3 | 327.44 | 0.09773 |

Independent three-GPU execution is `2.60x` the old three-thread throughput.
Per-worker generation times were `304.65s`, `318.22s` and `299.39s`, equivalent
to approximately `0.0361`, `0.0346` and `0.0334 pair/s`. The aggregate therefore
tracks the sum of three independent workers rather than one serialized model
loop.

## Physical read workers

Both runs published a complete 32-row TTS snapshot from the same logical input:

| `num_workers` | Load seconds | Stage seconds | Pair/s | Worker stage seconds |
| ---: | ---: | ---: | ---: | --- |
| 0 | 592.50 cold | 327.44 | 0.09773 | 304.65 / 318.22 / 299.39 |
| 2 | 30.28 warm | 339.17 | 0.09435 | 294.20 / 329.60 / 295.82 |

`num_workers=2` is about `3.5%` slower in aggregate. Two workers were slightly
faster and one was slower under additional GPU1 contention, so there is no
evidence that physical snapshot reads limit this Qwen TTS workload. Keep the
setting configurable, but use `0` as the current A100/Qwen TTS default. A MOSS
reference-audio factory needs its own controlled comparison because its
upstream rows include waveforms.

The first `num_workers=2` source commit exposed a NAS race in anydataset's
temporary parallel-part cleanup after all 32 rows had been written. Workspace
now uses DataLoader workers only inside device processes and performs final
snapshot assembly in one owning process. The failed root resumed its staged
rows and published without rescanning the source. This avoids both temporary
part cleanup and waveform tensor IPC.

## Load and memory

The first three-process TTS load spent about `588s` per worker blocked on cold
shared-storage page reads. After cache warm-up, the same three-process load took
about `26s` per worker and `30.28s` wall time. The cold result is not intrinsic
spawn overhead, but model-cache locality is part of bounded per-snapshot factory
latency and should be monitored separately from generation.

Every TTS worker reported approximately `4.42GB` peak allocated CUDA memory.
The original close path sometimes missed a queued final profile message when a
worker exited before `is_alive()` was checked. Commit `f9c7917` receives every
close response that was requested, and the second run reported all three GPUs.

Increasing `max_new_tokens` does not fill the card for one-sample synthesis.
One-source S2ST probes at `96`, `256` and `512` tokens reported respectively
`4.292GB`, `4.317GB` and `4.285GB` peak allocated memory. Generation terminates
before those larger caps matter, so this is not a useful placement lever.

## Batched Qwen backend probe

A direct Qwen CustomVoice probe then kept the S2ST runtime settings
`max_new_tokens=96` and `temperature=0.7`, alternated the configured `vivian`
and `ryan` speakers over representative Chinese and English texts, and swept
the backend's native text batch API on one shared A100. GPU2 already contained
about `6.1GiB` of unrelated allocations. The model was loaded once per sweep;
the table excludes load time. Warm loads took about 25 seconds, while one
additional high-batch sweep spent 453 seconds blocked on cold NAS reads.

| Batch | Seconds | Sample/s | Peak allocated GiB | Peak reserved GiB | Observed card GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.56 | 0.0865 | 4.05 | 4.11 | 10.74 |
| 2 | 12.73 | 0.1571 | 4.19 | 4.33 | 10.96 |
| 4 | 17.09 | 0.2340 | 4.78 | 5.47 | 12.10 |
| 8 | 16.91 | 0.4730 | 5.65 | 7.04 | 13.67 |
| 16 | 16.65 | 0.9610 | 7.18 | 10.10 | 16.73 |
| 24 | 17.76 | 1.3510 | 9.15 | 13.84 | 20.47 |
| 32 | 17.96 | 1.7821 | 10.90 | 17.76 | 24.40 |
| 40 | 19.44 | 2.0576 | 12.64 | 21.45 | 28.08 |
| 48 | 18.80 | 2.5527 | 14.39 | 24.85 | 31.48 |
| 56 | 18.65 | 3.0021 | 16.14 | 28.30 | 34.93 |
| 64 | 19.06 | 3.3580 | 17.89 | 31.32 | 37.95 |
| 72 | 19.69 | 3.6567 | 19.64 | 31.47 | 34.28 |
| 80 | 20.76 | 3.8528 | 21.39 | 30.44 | 36.91 |
| 88 | 20.33 | 4.3278 | 23.14 | 32.66 | 33.83 |
| 96 | 21.19 | 4.5295 | 24.89 | 32.08 | 34.89 |
| 104 | 20.84 | 4.9904 | 26.63 | 31.40 | 38.03 |
| 112 | 22.66 | 4.9426 | 21.08 | 32.29 | 32.82 |
| 120 | 22.67 | 5.2925 | 22.30 | 31.11 | 31.79 |
| 144 | 25.36 | 5.6782 | 25.98 | 32.22 | 34.82 |
| 168 | 24.05 | 6.9858 | 29.66 | 31.80 | 38.43 |
| 192 | 24.98 | — | 27.10 | 31.96 | OOM |

`Observed card GiB` is a post-generation `nvidia-smi` reading and includes the
unrelated allocations; it is not a continuously sampled peak. Batch 64 reached
`38,858MiB` total card occupancy, while a live sample during the high-batch
sweep reached 96% SM utilization. Batch 168 remained valid and produced
`80.8x` the batch-1 sample throughput, although batching efficiency was about
48% of ideal linear scaling. Batch 192 OOMed under the existing shared
allocation (the two unrelated processes used about `6.1GiB`); it is not proof
that a clean A100 cannot run batch 192.

This proves that native TTS batching, not DataLoader workers or token caps, is
the primary remaining S2ST throughput lever. The workspace producer now batches
both source and target synthesis and recursively splits OOM batches; the
pair-rate numbers earlier in this document remain the pre-batching process
scaling baseline. An end-to-end post-batching pair-rate probe is still required
before changing the three-GPU allocation recommendation.

## Factory balance and snapshot size

The uncontended translation model worker processed 32 pairs in `9.72s`, or
about `3.29 pair/s`. Including first-source planning, row freezing and snapshot
publication, its controller rate was `0.431 pair/s`. The three-GPU TTS factory
reached `0.0977 pair/s`; therefore one translation GPU still produces this
snapshot about `4.4x` faster than three TTS GPUs consume it. With four GPUs,
`1 translation : 3 TTS` is the closest fixed allocation, but translation does
not need a permanently reserved GPU and can run intermittently ahead of TTS.

At the measured warm three-GPU TTS rate:

- 32 pairs require about 5.5 minutes of stage time;
- 256 pairs require about 44 minutes;
- 10,000 pairs require about 28 hours.

A 10,000-pair S2ST snapshot is therefore too large for early incremental
publication on this device allocation. The public defaults remain an initial
8-source snapshot followed by 256-source increments. Larger snapshots may
reduce catalog count, but should be chosen only when day-scale publication
latency is acceptable.

## Validation

- Local repository: `384 passed`; Ruff and BasedPyright passed.
- Remote S2ST suite at `de97ab8`: `57 passed`.
- Remote finalization regression tests at `f9c7917`: `2 passed`.
- Both `num_workers=0` and `num_workers=2` roots load 32 source rows, 32
  translation rows and 32 TTS rows. TTS samples contain both source and target
  waveform views; upstream snapshots contain text only.
