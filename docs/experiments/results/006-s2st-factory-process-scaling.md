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
scaling baseline.

## End-to-end batched S2ST

Commit `725790e` was then exercised through the real S2ST producer and snapshot
publisher. All runs used `num_workers=0`, `max_new_tokens=96` and
`temperature=0.7`. The comparable 32-pair root was
`/mnt/pami202/zhuyin/dynamic/debug/s2st-batch-e2e-725790e`; the full-batch root
was `/mnt/pami202/zhuyin/dynamic/debug/s2st-batch128-full-725790e`.

| Pairs | TTS GPUs | Configured batch | Actual batch per GPU | Worker generation seconds | Controller seconds | Controller pair/s | Peak allocated GiB |
| ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| 32 | 3 | 128 | 11 / 11 / 10 | 36.35 / 35.65 / 37.52 | 46.04 | 0.6950 | 6.31 / 6.31 / 6.09 |
| 384 | 3 | 128 | 128 / 128 / 128 | 75.06 / 75.25 / 73.08 | 140.94 | 2.7246 | 31.49 / 23.53 / 23.53 |

Each actual batch applies once to source synthesis and once to target
synthesis. The 32-pair run made six native generation calls, published all
three stage snapshots, and improved the directly comparable controller rate by
`7.11x` over the old `0.0977 pair/s`. The 384-pair run exercised a complete
batch of 128 on every TTS process. Its workers generated at an aggregate
`5.10 pair/s`; single-process final snapshot assembly increased the controller
stage from about 75 to 141 seconds for a 744 MiB root.

Peak memory varied substantially despite identical row counts. GPU0 reached
31.49 GiB while GPU1 and GPU2 reached about 23.53 GiB, so text and waveform
length distribution remains relevant to placement. Batch 128 still completed
on all three shared A100s without an OOM.

The translation input for the 384-pair run used `train[:512]`. A cold cache
miss first generated the full 25,984,574-row Hugging Face Arrow split in about
222 seconds, and the model load spent 385 seconds on shared storage. These are
reported separately from the translation worker's 66.07-second generation
stage (`5.81 pair/s`) and are not intrinsic 384-row compute costs.

## End-to-end OOM fallback

A translation-only copy of the same 384-pair root was run on two TTS GPUs with
`batch_size=192`, giving each worker one real 192-row source batch and one
192-row target batch. Both workers OOMed for both operations. The producer
emitted four ordered split events, each exactly `192 -> 96 + 96`, and then
published the complete 384-pair TTS snapshot:

| TTS GPUs | Requested batch | Retried batches | Worker generation seconds | Controller seconds | Controller pair/s | Peak allocated GiB |
| ---: | ---: | --- | --- | ---: | ---: | --- |
| 2 | 192 | 96 + 96 | 162.08 / 168.32 | 233.48 | 1.6447 | 30.87 / 30.87 |

The OOM probe root is
`/mnt/pami202/zhuyin/dynamic/debug/s2st-batch192-oom-725790e`. It verifies the
real backend, spawned processes, source cache, target synthesis, ordered retry,
final assembly and publication path rather than only the unit-test helper.

## Factory balance and snapshot size

The 384-pair translation worker reached `5.81 pair/s` on one GPU, while the
three TTS workers reached an aggregate `5.10 pair/s` before final assembly.
This makes `1 translation : 3 TTS` a close compute-stage balance when both
factories have enough rows to fill their configured batches. Factory profiles
must still separate cold model/cache loads and owning-process snapshot assembly
from worker generation before changing that allocation.

At the measured batch-128 three-GPU controller rate:

- 32 pairs required 46 seconds because each process received only 10 or 11 rows;
- 384 pairs required 141 seconds, including about 66 seconds of final assembly;
- 10,000 pairs project to roughly one hour if waveform lengths and assembly
  scale similarly.

The public defaults remain an initial 8-source snapshot followed by 256-source
increments, which preserve early publication and bounded retry units. A
10,000-pair snapshot is now computationally feasible, but the 384-pair root was
already 744 MiB; a larger increment should be chosen with store size and final
assembly latency in mind rather than the obsolete pre-batching 28-hour estimate.

## Validation

- Local repository at `725790e`: `386 passed`; Ruff and BasedPyright passed.
- Remote S2ST suite at `de97ab8`: `57 passed`.
- Remote finalization regression tests at `f9c7917`: `2 passed`.
- Remote `725790e` published complete 32-pair and 384-pair batch-128 roots, plus
  a complete 384-pair batch-192 root after four source/target OOM split events.
- Both `num_workers=0` and `num_workers=2` roots load 32 source rows, 32
  translation rows and 32 TTS rows. TTS samples contain both source and target
  waveform views; upstream snapshots contain text only.

## 10k longrun follow-up

The first 10k supervisor run on Fudan `121` used workspace `f37a631`, one
translation A100 and three TTS A100s. It is no longer running. The old
translation entrance first resumed `1,200,000` cached WMT19 decisions and
computed the remaining `24,784,574`, reaching all `25,984,574` rows in
`11,904s` at `2,082 sample/s`. Only then did it publish the initial 8-pair
source snapshot.

The translation worker loaded in `25.57s` and generated all 8 rows in `17.79s`.
It returned its close acknowledgement and `1.40GiB` peak allocation, but the
parent still classified the process as hung when Python/Torch finalization
exceeded the subsequent 30-second join. The controller therefore did not
publish the completed translation snapshot. This is a process-lifecycle bug,
not translation throughput or CUDA OOM.

The replacement design has a CPU-capable `decisions` factory that publishes
one bounded decision window per explicit call; WMT19-backed S2ST readers consume
the committed prefix without waiting for full filter coverage. The worker pool
now treats `_WorkerClosed` as the completion boundary: it may force-reap a
process that remains alive after that acknowledgement without failing the
stage. Local regression coverage passes before the next remote submission.

## Cross-host shared-root probe

On 2026-08-09, workspace `d7c5da9` and AnyDataset `d8a0262` were exercised on
Fudan `121` and `125` using the shared root
`/mnt/pami202/zhuyin/dynamic/debug/s2st-global-concurrency-d7c5da9-125-0809a`.
The CPU decisions factory ran on 121; translation used 125 GPU0 and TTS used
125 GPU1. Every process used `S2ST_NUM_WORKERS=2`; model factories used
`batch_size=8`, and TTS used `max_new_tokens=96` and `temperature=0.7`.

The first downstream launch correctly returned `translation=idle` and
`tts=waiting` because its upstream decision prefix was not yet visible. A
retry through the real `jobs/s2st/producer.sh` wrapper, with the shared
`ANYDATASET_HOME=/mnt/pami202/zhuyin/anydataset`, published a 100,000-row
decision window in 116.1 seconds. Translation then published its initial
8-pair source and text snapshot: source freezing took 407.2 seconds, model
translation took 32.5 seconds, and the profile reported 1.40 GiB peak
allocation. TTS published the 8-pair waveform snapshot in 44.8 seconds after
31.8 seconds of model load, with 5.65 GiB peak allocation.

The initial cross-host read exposed a portability bug in catalog identities:
the old AnyDataset identity included host-local `st_dev`, `st_ino`, and
`st_ctime_ns`, so 121 rejected an index written on 125 despite identical
content. AnyDataset `d8a0262` now uses host-independent metadata and keeps a
content-digest fallback for legacy catalogs. After both hosts fast-forwarded to
that revision, `source`, `translation`, and `tts` reopened successfully on
both machines with fixed length 8. Source samples expose text; translation
samples expose source/target text; TTS samples expose source/target text and
audio. The optional SoX warning did not affect synthesis.

This validates shared catalog publication, independent factory/device state,
and cross-host fixed-prefix reads. It does not claim that a one-shot downstream
factory polls for upstream growth: callers must rerun or wrap the producer when
an upstream snapshot becomes available.

## RTX 2080 Ti cross-host incremental probe

On 2026-08-09, workspace `088dc4c` and AnyDataset `cf99aa9` resumed the shared
384-pair root
`/mnt/pami202/zhuyin/dynamic/debug/s2st-commit-f9d29e3-145-a` on Fudan `122`.
The first 100,000 WMT19 decisions and five incomplete frozen-source rows had
been written from `145`; `122` completed source, translation and TTS without
copying or resetting that state. A final read on `145` immediately loaded all
384 TTS rows, including both 24 kHz waveform views. The complete root occupied
745 MiB.

The source fix in `088dc4c` opens each logical source slot once per freeze and
uses its batch-read API when available. This removed the previous per-row
WMT19 reopen cost: one 384-source stage completed in less time than the earlier
eight-source cross-host stage. Source planning, freezing and single-writer
assembly still dominated this initial revision and remain a separate CPU/NAS
optimization target.

| Stage | Placement and parameters | Load seconds | Worker seconds | Controller seconds | End-to-end rate | Peak allocated |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| decisions | 122 CPU, `batch_size=1024`, `num_workers=2` | - | - | 46.43 | 2,154 sample/s for the second 100k window | - |
| source | 122 CPU/NAS, 384 new sources | - | - | 346.47 | 1.11 source/s including planning and assembly | - |
| translation | 122 GPU0, RTX 2080 Ti, `batch_size=128`, `num_workers=0` | 78.97 | 70.99 | 124.54 | 5.41 pair/s worker; 3.08 pair/s controller | 4.40 GiB |
| TTS | 122 GPU1/2/3, RTX 2080 Ti, `batch_size=16`, `num_workers=0` | 83.08 | 503.77 / 503.80 / 476.45 | 611.08 | 0.76 pair/s workers; 0.63 pair/s controller | 6.58 GiB each |

The translation factory's full post-load step was 471.32 seconds because it
also owned the 346.47-second source stage. Translation itself used about
8.37 GiB of card memory according to a live `nvidia-smi` sample. TTS sustained
roughly 70-75% SM utilization on all three cards, briefly reached 95% during
decode, and used about 9.27 GiB per card in live samples. No recursive OOM
split occurred at batch 16. Each TTS pair generated one source and one target
waveform; after the slowest worker finished, final assembly added about 107
seconds to the controller stage.

For an 11 GiB RTX 2080 Ti, use translation `batch_size=128,num_workers=0` and
TTS `batch_size=16,num_workers=0,max_new_tokens=96,temperature=0.7` as the
best currently validated production settings. These are end-to-end validated
points, not measured tuning ceilings. Translation has no recursive OOM split,
and the live batch-128 footprint leaves too little evidence to recommend a
larger batch. TTS batch 16 already uses most of the card; test any larger value
on an isolated root and keep recursive OOM splitting enabled. The steady model
workers did not show an input-read stall, so this probe provides no reason to
increase `num_workers` above zero for either model factory.

## RTX 3090 native batch sweep

On 2026-08-09, the Qwen translation and CustomVoice backends were swept on two
clean RTX 3090 devices on Fudan `125`. Both used the canonical
`py312-cu129` runtime and pinned S2ST model profiles. Each point had one warm-up
call followed by three measured calls; model loading, source freezing, store
reads and snapshot assembly were excluded. The initial full sweep loaded the
translator in 54.2 seconds and TTS in 56.5 seconds.

The translation sweep used the native Qwen3 0.6B batch API:

| Batch | Seconds/batch | Sample/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: |
| 1 | 0.338 | 2.96 | 1.13 |
| 2 | 0.337 | 5.93 | 1.14 |
| 4 | 0.340 | 11.76 | 1.15 |
| 8 | 0.346 | 23.14 | 1.20 |
| 16 | 0.347 | 46.11 | 1.26 |
| 32 | 0.371 | 86.21 | 1.40 |
| 64 | 0.433 | 147.79 | 1.68 |

A clean-card follow-up used a representative four-sentence English mix and
extended the useful range. Text mix changed absolute throughput, but the batch
trend remained monotonic:

| Batch | Seconds/batch | Sample/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: |
| 32 | 0.485 | 65.96 | 1.41 |
| 64 | 0.593 | 107.98 | 1.71 |
| 96 | 0.640 | 149.89 | 2.00 |
| 128 | 0.711 | 179.95 | 2.30 |
| 160 | 0.762 | 210.01 | 2.59 |
| 192 | 0.821 | 233.98 | 2.89 |
| 256 | 1.006 | 254.49 | 3.48 |

Batch 256 is the best observed translation point and exactly covers one
default 256-source increment on a single translation GPU. Larger batches would
not improve one-step latency for that public growth schedule, so they were not
tested. Use translation `batch_size=256` on a clean RTX 3090 when a full
increment is available; smaller early snapshots naturally run at their actual
row count.

The first TTS sweep used the canonical alternating Chinese/English and
`vivian`/`ryan` input mix with `max_new_tokens=96` and `temperature=0.7`:

| Batch | Seconds/batch | Sample/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: |
| 1 | 9.834 | 0.102 | 4.09 |
| 2 | 11.534 | 0.173 | 4.29 |
| 4 | 12.722 | 0.314 | 4.78 |
| 8 | 13.015 | 0.615 | 5.65 |
| 16 | 13.868 | 1.154 | 7.40 |
| 24 | 14.322 | 1.676 | 9.15 |
| 32 | 13.229 | 2.419 | 10.90 |
| 40 | 13.534 | 2.956 | 12.64 |
| 48 | 13.702 | 3.503 | 14.39 |
| 56 | 13.356 | 4.193 | 16.14 |
| 64 | 14.750 | 4.339 | 17.89 |
| 72 | 16.075 | 4.479 | 19.64 |
| 80 | 16.193 | 4.941 | 16.17 |

The non-monotonic allocated-memory reading at batch 80 was reproduced on a
fresh process, so a second clean-card sweep extended the range rather than
extrapolating from that counter. Batch 88 completed three measured calls at
17.60 seconds/batch and `5.00 sample/s`; batch 96 OOMed in speech-tokenizer
decode after the process reached 23.19 GiB in-use memory. The producer's
recursive split fallback handles this class of generation OOM, but steady-state
operation at the failure boundary adds retry latency.

For the canonical short-text mix, batch 88 is the best observed RTX 3090 TTS
throughput point. Use `batch_size=80` as the production starting point to leave
room for longer waveforms and allocator fragmentation; use 88 only for a clean
card and a controlled text-length distribution. Keep OOM splitting enabled.

This benchmark isolates native model generation. It does not measure
`num_workers`, which only affects physical upstream reads in the full factory.
The controlled A100 factory comparison above found no benefit from 2 workers,
so `num_workers=0` remains the compute-bound Qwen TTS recommendation until an
RTX 3090 end-to-end reader sweep demonstrates a stall. The cross-host run's
`num_workers=2` result proves correctness, not a worker-count optimum.

Combining the measured stages gives the current device-specific guidance:

| Stage | Device | Recommended parameters | Evidence boundary |
| --- | --- | --- | --- |
| decisions | 121 CPU | `batch_size=1024`, `num_workers=2` | Observed 100k window at 862 sample/s; not a controlled worker sweep |
| source freeze | 121 CPU/NAS | no model batch parameter | 407.2 seconds for the first 8 cross-host rows; profile separately |
| decisions | 122 CPU | `batch_size=1024`, `num_workers=2` | Second 100k window at 2,154 sample/s; not a controlled worker sweep |
| source freeze | 122 CPU/NAS | batch source-slot reads | 346.47 seconds for 384 rows including planning and assembly |
| translation | 122 RTX 2080 Ti | `batch_size=128`, `num_workers=0` | Best validated end-to-end point; higher batches were not swept |
| TTS | 122 RTX 2080 Ti | `batch_size=16`, `num_workers=0` | 9.27 GiB live use on an 11 GiB card; no OOM split |
| translation | 125 RTX 3090 | `batch_size=256`, `num_workers=0` | Best applicable native point, 254.49 sample/s; full snapshot assembly excluded |
| TTS | 125 RTX 3090 | `batch_size=80`, `num_workers=0` | 88 is the 5.00 sample/s tuning ceiling; 96 OOMed |
