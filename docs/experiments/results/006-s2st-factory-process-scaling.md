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
