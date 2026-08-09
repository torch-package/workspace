# Common Voice LongCat Batch Sweep

## Outcome

The native length-aware follow-up supersedes the old exact-length-grouping
recommendation: use tokenizer batch 8, eight decode workers and prefetch factor
2 on a 24 GB card. On the same resumed 896-row prefix, batch 8 reached 59.0
provider sample/s; batch 16 and 32 fell to 57.7 and 54.6 while reserved memory
rose from 12.30 GiB to 19.00 and 22.87 GiB. Batch 128 OOMed and recovered as
64 + 64. Filling VRAM is counterproductive because larger sequential batches
encode more padded audio after LongCat has reached its useful compute plateau.

The earlier batch-4,096 recommendation below applies only to the historical
provider that formed hundreds of exact `(sample_rate, decoded_length)` groups
inside one large outer batch. It reached 31.53 provider sample/s and 28.95 wall
sample/s while `nvidia-smi` peaked at about 17.4 GiB. These measurements remain
useful as a before/after baseline, but they are not current launch settings.

The low-memory batch-8 result in
[`005-common-voice-longcat-throughput-resume.md`](005-common-voice-longcat-throughput-resume.md)
therefore describes only that lifecycle probe. It is not a production
scheduling requirement. Reserve at least 20 GB per device for the batch-4,096
configuration on 24 GB cards.

A fixed-20% padding follow-up on that historical path showed that the outer
batch-sample cap reached its plateau between 512 and 1,024 at locality 2,048.
The retained sections document why outer planner tuning could not enlarge the
actual tokenizer calls before native length-aware batching was added.

## Single-Device Sweep

| Batch cap | Provider sample/s | Wall sample/s | `nvidia-smi` peak | OOM |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 9.66 | 6.28 | 3.64 GiB | 0 |
| 16 | 9.61 | 6.26 | 3.69 GiB | 0 |
| 32 | 16.47 | 8.82 | 3.87 GiB | 0 |
| 64 | 16.97 | 9.67 | 3.81 GiB | 0 |
| 128 | 17.29 | 11.81 | 4.26 GiB | 0 |
| 256 | 18.48 | 11.94 | 4.36 GiB | 0 |
| 512 | 19.12 | 14.61 | 7.08 GiB | 0 |
| 1,024 | 23.48 | 19.64 | 6.51 GiB | 0 |
| 2,048 | 28.05 | 24.84 | 7.65 GiB | 0 |
| 4,096 | 31.53 | 28.95 | 17.36 GiB | 0 |
| 8,192 | 35.38 | 32.61 | 22.43 GiB | 0 |
| 12,288 | 40.12 | 36.65 | about 21.2 GiB sampled; 23.1 GiB reserved | 0 |
| 16,384 | 30.58 | 29.21 | 22.78 GiB; 23.2 GiB reserved | 0 |

The first 16,384 samples contain about 100,957.88 seconds of audio. Provider
audio throughput was about 190.8 audio-sec/s at batch 4,096, 215.4 at 8,192,
245.7 at 12,288, and then fell to 188.4 at 16,384. This confirms that the
16,384 point is a real throughput regression rather than a sample-count
artifact.

Reader service was roughly 9,900-15,700 sample/s and writer service roughly
456-537 sample/s at the larger points. Output-queue blocking remained zero.
The provider boundary dominates; writer backpressure rose from 4.05 seconds at
batch 4,096 to 15.15 seconds at batch 16,384 but does not explain the provider
regression.

## Resume

The batch-4,096 store was restarted with a complete target prefix of 8,192.
The progress stream began with:

```text
resumed=4096 | run=0
```

The run summary reported `resumed_samples=4096`, `processed_samples=4096`, and
`completed_samples=8192`. It completed without OOM or output-queue blocking.
The new provider call ran at 27.46 sample/s; restart preserved the first prefix
instead of recomputing it.

## Concurrency

Two independent single-device processes ran concurrently, each processing
1,664 samples with a batch cap of 2,048:

| Worker | Provider sample/s | Wall sample/s | Writer backpressure |
| --- | ---: | ---: | ---: |
| GPU 0 | 35.93 | 24.04 | 1.95 s |
| GPU 1 | 24.70 | 18.50 | 1.76 s |

The critical-path aggregate provider rate was about 49.4 sample/s, or 88% of
twice the one-device batch-2,048 baseline. This supports independent device
workers, but it is not a substitute for the actual six-device controller path.
A two-device controller attempt spent more than five minutes in uninterruptible
source-prepare I/O with both GPUs idle and was stopped without touching other
jobs.

## OOM Boundary

No completed sweep point emitted an OOM event, so the generic split fallback
was not exercised naturally. An isolated batch-20,000 attempt also did not
reach OOM: after the cached source-prepare event it remained in
`rpc_wait_bit_killable` with zero completed samples, about 15 GB RSS, and an
idle GPU for 7 minutes 38 seconds. The owned process was terminated with
`SIGTERM`.

This is an I/O degeneration point, not evidence that OOM recovery failed.
Batch 16,384 is already slower and memory-heavier than useful production
settings, so forcing a still larger resident batch is not justified for the
10,000-sample snapshot cadence.

## Snapshot and Cross-Host Read

The canonical store remained unchanged with one unsealed snapshot:

```text
revision=0, start=0, sample_count=10000
```

Hosts `125`, `144`, and `145` each reported `completed=10000`,
`expected=1177171`, and loaded all 10,000 samples with the same first and last
audio/text references. Cross-host access is working.

Ten thousand samples remain a reasonable snapshot size. With six devices,
each worker receives about 1,667 samples, so a batch cap above 2,048 does not
increase the first snapshot's effective provider batch. Batch 4,096 is retained
as a safe cap for larger run windows and uneven partitions; batch 8,192 or
12,288 should be explicit aggressive experiments, not defaults.

## Remaining Gate

The production task is still a `probe`, not `ready`. The compatible workspace,
AnyDataset, and AnyTrain revisions must be integrated in a clean remote
checkout, and the public producer must complete one production-shaped
six-device run. GPUs 2-5 on host `125` were occupied by another user's jobs, so
this experiment used only the idle devices and did not preempt them.

## LongCat Encoder Boundary

The production LongCat path is instrumented at the AnyTrain boundary rather
than inside the model implementation. Setting
`ANYTRAIN_LONGCAT_DEBUG_LOG=/path/to/longcat.jsonl` records one JSONL event per
`LongCat.encode()` call with the input batch/shape and audio seconds, encoder
output shapes, synchronized elapsed time, CUDA allocated/peak/reserved bytes,
and encoder exception details. Waveform and token values are intentionally not
recorded. The default is disabled.

The boundary unit test passed in the AnyTrain tree (`12 passed`), and the
AnyDataset LongCat compatibility tests passed (`2 passed`). A direct 125 probe
could not produce a real trace because that shared checkout is not a compatible
producer environment: its workspace still calls the old `AudioTokenizerSpec`
fields (`acoustic_layout`), and bypassing that layer reaches an AnyDataset
provider that still expects the removed `code_spec.view` field. The model
weights are present in the explicit sweep cache, so this is a revision-integration
blocker, not a LongCat or OOM result. The remote checkout revisions at probe
time were workspace `d7c5da9`, AnyDataset `d8a0262`, and AnyTrain `c808ae5`, all
with unrelated uncommitted migration changes.

## Provider Breakdown Follow-Up

An in-process profile on the clean compatible revisions used by the sweep
(workspace `48cded3`, AnyDataset `103dfc3`, AnyTrain `29dc073`) decomposed one
4,096-sample provider call without recording waveform or token values:

| Provider stage | Seconds | Share of provider call |
| --- | ---: | ---: |
| Common Voice file decode and batch padding | 89.51 | 58.3% |
| tokenizer/encoder calls and output conversion | 62.76 | 40.9% |
| profile overhead/rounding | 1.19 | 0.8% |

The call created 577 exact `(sample_rate, length)` groups. Their mean size was
7.1 and maximum size 32; 95 groups were singletons, 245 had at most four
samples, and 400 had at most eight. The source prefix contains 24,749.5 audio
seconds, while the provider first allocates a `[4096, 1, 628992]` FP32 padded
tensor, about 9.6 GiB, equivalent to 161,022 seconds or 6.51x the true audio
duration. The grouped clips submit 62,706.7 padded audio-seconds to the
tokenizer, but
the oversized host tensor is allocated before those clips are made.

This makes the primary bottleneck the provider's sequential file decode plus
global max-length padding, not writer backpressure and not an OOM fallback.
The sweep telemetry agrees: at batch 16,384 the process RSS reached 55.35 GiB,
GPU power averaged 152 W with an 823 MHz mean SM clock and 59.1% zero-utilization
samples, versus 175 W/1,123 MHz/51.9% at batch 4,096. The provider occupied
95.5% of wall time at 16,384, while output-queue blocking remained zero.

The next optimization target is therefore upstream waveform preparation:
decode/prepare audio in parallel and length-bucket before collation so one
global maximum does not allocate tens of GiB. Until that path exists, raising
the batch cap cannot improve the 16,384 point and increases host-memory and
clock-throttling risk.

## Cost Planner Check

The remembered AnyDataset optimization is real, but it belongs to
`MapStyleABC.dataloader(costs=..., max_padding_ratio=...)`. Its bounded-lookahead
planner sorts candidate indexes by a lightweight integer cost before the
DataLoader collates them. `ViewMaterializer.write()` does not accept `costs` or
`max_padding_ratio`; its `_loader()` calls `sample_index_loader()` with a fixed
`batch_size`, so the LongCat producer never enters that planner.

Common Voice currently cannot supply the needed cost cheaply. `cost_row(0)` is
the raw TSV mapping (`path`, sentence and vote/label fields), and the parsed
sample exposes only `AudioView.FILE`, speaker ID and labels; no duration metadata
is present. Computing duration inside the cost callable would decode the same
audio that the provider later decodes, defeating the optimization.

As a distribution-only simulation, treating the measured 4,096 waveform
lengths as costs and applying the existing `max_padding_ratio=0.2` planner
produced the following possible plans. These are not end-to-end throughput
measurements because the source order and cost lookup path were not replayed:

| Planner window | Planned batches | Max batch | Mean padding ratio |
| ---: | ---: | ---: | ---: |
| 256 | 17 | 256 | 5.3% |
| 1,024 | 6 | 1,024 | 13.0% |
| 4,096 | 5 | 1,761 | 18.2% |

The reusable fix is therefore two-part: persist a duration/sample-length sidecar
during Common Voice prepare, then let materialization consume the cost-aware
index plan while preserving fixed indexes for resume and six-device sharding.
Until that integration exists, the current sweep is measuring the fixed-batch
path and the `batch=4096` cap remains the conservative choice.

## Evidence

- Sweep root:
  `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808`
- Per-point structured events: `<point>/events/events.jsonl`
- Per-point telemetry: `<point>/gpu.csv`, `<point>/probe.log`, and
  `<point>/time.txt`
- High-batch restart events:
  `batch4096_single/events_resume8192/events.jsonl`
- Provider decomposition:
  `batch4096_provider_profile/provider_profile.json`
- Revisions: workspace `48cded39`, AnyDataset `103dfc3e`, AnyTrain `29dc0734`

## Cost-Aware End-to-End A/B

The remembered `costs` optimization was measured through the existing
AnyDataset planner, without changing the materializer or LongCat provider. The
probe used `soundfile.info()` only to emulate a persisted Common Voice length
sidecar, then passed the planner's actual index batches to the same
`with_batch_view_provider()` boundary. Audio and token values were not retained
in the report.

The first comparison used the same first 4,096 samples and a warm file cache:

| Plan | Batches | Padding ratio | Provider | Waveform/pad | Tokenizer | Peak RSS | CUDA reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, one batch | 1 | 61.1% | 86.37s | 21.76s | 63.36s | 14.60 GiB | 17.19 GiB |
| Cost-aware, window 4,096 | 5 | 19.9% | 82.84s | 19.77s | 62.30s | 5.16 GiB | 15.06 GiB |

The warm provider speedup is only 4.1%, while the host resident-set reduction
is 64.7% and the padded waveform work is reduced by 51.4%. This is the correct
attribution: cost-aware planning is primarily a memory and tail-risk fix once
the source files are warm; it does not make LongCat encoding faster.

Two adjacent, previously unswept prefixes exposed an additional constraint:

| Prefix/plan | Batches | Padding ratio | Provider | Waveform/pad | Tokenizer | Peak RSS | CUDA reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Offset 100,000, fixed | 1 | 61.1% | 84.78s | 22.83s | 60.82s | 14.36 GiB | 19.72 GiB |
| Offset 104,096, cost-aware window 4,096 | 5 | 19.5% | 258.54s | 196.43s | 61.26s | 5.42 GiB | 21.26 GiB |
| Offset 108,192, cost-aware window 256 | 42 | 19.9% | 143.27s | 45.60s | 96.38s | 2.62 GiB | 6.92 GiB |

The adjacent prefixes have similar audio mass (about 24.5k audio seconds), so
the 3.05x slowdown at window 4,096 is not an encoder regression. One reordered
batch spent 129s in waveform preparation while the GPU was idle and the
process was in `rpc_wait_bit_killable`; the large lookahead turns source reads
into a high-latency access pattern on the NAS. A small window avoids that stall,
but window 256 splits exact rate/length groups across 42 provider batches:
tokenizer calls grow from about 579 to 2,832 and tokenizer time grows by 53%.

There is also a resource bound not expressed by padding ratio alone. The
window-4,096 cost plan included a three-sample 48 kHz group with approximately
893k frames; its CUDA reserved peak reached 21.26 GiB even though aggregate
padding was only 19.5%. The production planner therefore needs both a bounded
lookahead and an explicit maximum raw waveform length/batch budget, with the
existing OOM split fallback retained.

The sidecar scan took 0.7s on the warm first prefix and 5.8-9.0s on the
adjacent prefixes with 16 metadata workers. That cost must be paid once during
Common Voice prepare and persisted; recomputing durations at every materialize
run would add avoidable NAS I/O and can overlap neither model loading nor GPU
work. `soundfile` frame counts differed from the actual torchaudio decode by a
small codec-delay offset, so a production sidecar should record the decoder's
canonical frame count or use a small padding-ratio safety margin.

After the window-256 point, 125's NVIDIA driver stopped accepting new CUDA
contexts (`CUDA unknown error`); `nvidia-smi` reported GPU 0
`GPU Recovery Action: Reboot`. No process was left running and no other GPU
task was interrupted. Further window-1,024 measurement is pending driver
recovery and is not represented as a result.

The cost-aware artifacts are under:

- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/cost_ab_full`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/cost_ab_baseline_matched`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/cold_baseline_offset100000`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/cold_cost_offset104096`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/cold_cost_window256_offset108192`

## Hard Locality-Window Follow-up

On 2026-08-09, three additional cold-prefix probes ran on `145` GPU 5
(RTX 4090 D 24 GiB). The probe split the sampler stream at hard source-order
boundaries before invoking the existing cost planner. In a single-rank run this
produces the same index batches as the new AnyDataset `locality_window`
boundary; the public `LoadingPlan` API itself is covered separately by local
unit and public-API tests.

For comparability with the earlier results, the detached debug worktrees used
workspace `48cded39`, AnyDataset `103dfc3`, and AnyTrain `29dc073`. Each point
used 4,096 adjacent samples with about 24.4k-24.7k audio seconds, a 20% padding
limit, and a planning window equal to the hard locality window.

| Locality | Batches | Max batch | Padding | Provider | Waveform/pad | Tokenizer | Calls | Peak RSS | CUDA allocated | CUDA reserved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 19 | 494 | 19.9% | 93.77s | 21.02s | 71.24s | 1,590 | 3.58 GiB | 4.17 GiB | 9.70 GiB |
| 2,048 | 9 | 1,026 | 19.5% | 67.12s | 19.78s | 46.07s | 913 | 4.52 GiB | 4.72 GiB | 8.38 GiB |
| 4,096 | 5 | 2,085 | 19.5% | 61.08s | 20.71s | 39.18s | 558 | 5.79 GiB | 6.63 GiB | 15.35 GiB |

The 4,096 point did not reproduce the earlier 196-second waveform stall, so
that failure is an intermittent NAS tail rather than deterministic cost-planner
work. It remains operationally relevant: the earlier 4,096 cold point took
258.54 seconds and reserved 21.26 GiB, while the new 4,096 point again produced
the largest batch and highest resident/reserved memory of this follow-up.

A 2,048-sample locality window is the production preset compromise. It reaches
91.0% of the measured 4,096 throughput while halving the maximum batch and
bounding reordered reads to half the source span. The 1,024 point is safer but
creates 74% more tokenizer calls than 2,048 and takes 40% longer. Use 4,096 as
an explicit throughput override only when storage locality is known to be warm
or local and the existing OOM fallback is acceptable; use 1,024 when NAS tail
latency or host-memory pressure dominates.

Artifacts:

- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/locality1024_offset112288_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/locality2048_offset116384_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/locality4096_offset120480_145`

## Fixed-20% Batch-Cap Follow-up

On 2026-08-09, the same uncontended `145` GPU 7 and source prefix were used to
sweep `max_batch_samples` while keeping locality and planning windows at 2,048
and `max_padding_ratio=0.2`. The 4,096 cap is the earlier nonbinding control;
all points use samples `124576:128672` and the same pinned revisions.

| Batch cap | Planned batches | Max planned batch | Actual padding | Provider | Audio throughput | Tokenizer calls | Max tokenizer batch | Peak RSS | CUDA allocated | CUDA reserved | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 18 | 256 | 9.9% | 72.55s | 335.12 audio-sec/s | 964 | 22 | 3.25 GiB | 5.43 GiB | 12.74 GiB | 0 |
| 512 | 10 | 512 | 15.1% | 70.88s | 343.00 audio-sec/s | 959 | 22 | 3.88 GiB | 5.43 GiB | 10.19 GiB | 0 |
| 1,024 | 10 | 1,019 | 19.9% | 70.74s | 343.66 audio-sec/s | 963 | 22 | 4.59 GiB | 5.43 GiB | 6.37 GiB | 0 |
| 4,096 | 10 | 1,042 | 19.9% | 71.25s | 341.22 audio-sec/s | 962 | 22 | 4.58 GiB | 5.43 GiB | 6.37 GiB | 0 |

The useful plateau begins at a cap of approximately 512, and 1,024 is within
0.2% of the best measured provider time. A cap above the natural 1,042-sample
plan cannot enlarge the batch at this locality and padding limit. More
importantly, CUDA allocated memory and the maximum tokenizer-call batch remain
constant while CUDA reserved memory decreases as the outer cap increases. The
12.74 GiB reserved at cap 256 is allocator caching or fragmentation caused by
the different batch composition, not a larger useful model working set.

Keep padding fixed at 20% and leave `max_batch_samples` nonbinding for the
locality window. Increasing useful batch size requires a larger candidate pool:
the separate fixed-padding locality-4,096 point raises the maximum planned
batch to 2,085, the maximum tokenizer batch from 22 to 32, and CUDA reserved
memory to 15.35 GiB while cutting provider time by 9.0%.

Artifacts:

- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/bs256_pad020_gpu7_offset124576_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/bs512_pad020_gpu7_offset124576_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/bs1024_pad020_gpu7_offset124576_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/padding020_gpu7_offset124576_145`

## Fixed-2,048 Padding-Limit Diagnostic

On 2026-08-09, a same-prefix control sweep ran on an otherwise empty `145`
GPU 7. All points used samples `124576:128672`, locality and planning windows
of 2,048, and the same pinned revisions as the hard-locality follow-up. A first
set of GPU-0 measurements was discarded after another user's process began
using 4.87 GiB on that device during the sweep. The table below contains only
the uncontended GPU-7 reruns with 200 ms `nvidia-smi` telemetry.

| Padding limit | Outer batches | Max outer batch | Actual padding | Provider | Audio throughput | Tokenizer calls | Max tokenizer batch | Peak RSS | `nvidia-smi` peak | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 10 | 1,042 | 19.9% | 71.25s | 341.22 audio-sec/s | 962 | 22 | 4.58 GiB | 6.82 GiB | 0 |
| 50% | 5 | 2,046 | 49.8% | 71.03s | 342.27 audio-sec/s | 955 | 22 | 8.04 GiB | 6.88 GiB | 0 |
| 80% | 2 | 2,048 | 50.9% | 69.80s | 348.28 audio-sec/s | 954 | 22 | 8.37 GiB | 6.88 GiB | 0 |

The 80% setting reached the full 2,048-sample locality windows, whose measured
padding was 50.9%; raising the limit further cannot enlarge these outer
batches. Across all three points, the provider received exactly 4,096 samples
and `1,019,187,072` unpadded waveform elements. Its maximum tokenizer-call
batch remained 22, and the Torch CUDA peak remained approximately 5.43 GiB
allocated and 6.44 GiB reserved. Relaxing padding from 20% to the full-window
case therefore improved provider time by only 2.0%, within ordinary run-to-run
and NAS variation, while increasing peak host RSS by 83%.

At locality 2,048, neither `max_batch_memory` nor the padding limit can turn the
unused device memory into a larger tokenizer batch: the former was already set
to the complete window cost, and the provider boundary trims and regroups the
outer padded waveform. Keep the 20% padding limit. To increase useful CUDA
parallelism, enlarge locality instead; the measured locality-4,096 point cut
provider time by 9.0% and raised CUDA reserved memory to 15.35 GiB. This is the
Common Voice LongCat production override on an empty 24 GB card when recursive
OOM fallback is acceptable.

Artifacts:

- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/padding020_gpu7_offset124576_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/padding050_gpu7_offset124576_145`
- `$DYNAMIC_HOME/debug/common_voice_longcat_batch_sweep_20260808/padding080_gpu7_offset124576_145`

## Native Length-Aware Batch Follow-Up

On 2026-08-09, compatible feature revisions replaced exact
`(sample_rate, decoded_length)` tokenizer grouping with LongCat's public
length-aware batch API. Common Voice now decodes, converts to mono and resamples
to the tokenizer's pinned 16 kHz rate in DataLoader workers. The provider pads
one same-rate waveform batch, calls
`get_semantic_codes_with_lengths()` / `get_acoustic_codes_with_lengths()` once,
and trims every named stream with the returned acoustic code length. Tokenizers
without this capability retain the exact-length fallback.

A 16-sample integration smoke published a complete snapshot with one LongCat
call. The waveform batch was `[16, 1, 164352]`, the code tensors were
`[16, 172]` and `[16, 3, 172]`, and the valid acoustic lengths ranged from 72
to 171. LongCat semantic lengths were either equal to the acoustic length or
one frame longer for 7 of 16 samples; the extra semantic tail frame was
discarded, matching the official inference path. The call took 1.51 seconds
including first-call warm-up and peaked at 6.54 GiB allocated / 7.05 GiB
reserved.

Length-aware batch-1 and batch-16 runs agreed on all 16 valid lengths. Their
discrete outputs differed at 18 of 7,316 valid stream positions (0.246%). The
differences were sparse and not confined to the tail, so the official CUDA
batch API is not bit-invariant across batch shapes. This observation alone
cannot distinguish masked-padding effects from batch-shape numerical changes.
Committed snapshot rows remain stable; changing batch size or entering OOM
split recovery can produce a small number of different token IDs for newly
materialized rows.

The throughput sweep used an otherwise empty `145` GPU 7 (RTX 4090 D, 24 GiB),
eight decode workers and the same Common Voice prefix. Batch 128 intentionally
tested recovery: the first call OOMed while requesting another 5.04 GiB after
18.15 GiB had been allocated, then the materializer split it into 64 + 64 and
published all 128 samples.

| Batch | Samples | Provider sample/s | Padded audio seconds | Encoder sample/s | Peak allocated | Peak reserved | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,024 | 57.8 | 8,048.1 | 63.2 | 3.83 GiB | 8.53 GiB | 0 |
| 8 | 896 resumed | 59.0 | 7,668.3 | 63.4 | 4.86 GiB | 12.30 GiB | 0 |
| 16 | 896 resumed | 57.7 | 8,298.8 | 61.9 | 6.93 GiB | 19.00 GiB | 0 |
| 32 | 896 resumed | 54.6 | 8,866.6 | 58.5 | 11.06 GiB | 22.87 GiB | 0 |
| 64 | 128 | 37.8 | 1,299.5 | 39.8 | 17.99 GiB | 20.99 GiB | 0 |
| 128 | 128 | 20.8 | 1,299.5 after split | 55.1 after split | 18.15 GiB | 20.91 GiB | 1 |

The resumed 8/16/32 points cover the same 896 source rows. Moving from batch 8
to 16 and 32 increased padded audio work by 8.2% and 15.6%, reduced provider
throughput, and drove allocator reservation close to the device limit. Filling
VRAM is therefore the wrong objective for this workload: LongCat reaches its
useful compute plateau by batch 8, after which larger batches mostly encode
padding. The production default is batch 8 with eight decode workers and
prefetch factor 2. Keep recursive OOM fallback enabled, but do not use batch 64
or 128 as a steady-state setting.

Both batch-8 and batch-16 stores resumed from 128 to 1,024 committed samples
without recomputing the prefix. Artifacts are under
`$DYNAMIC_HOME/debug/common_voice_longcat_length_aware_20260809`.

## Current Lifecycle Revalidation

On 2026-08-10, the length-aware path was rerun after the current AnyDataset
`2cf7b26` and workspace `b7486e6` changes, with AnyTrain `431668b`, on `145`
GPU 0 (RTX 4090 D, 24 GiB). The cold cache first downloaded the 2.19 GB encoder
and 650 MB decoder; that download is excluded below. Warm provider setup took
6.9-7.1 seconds per producer invocation.

The producer first committed `[0,16)`, resumed at 16 to commit `[16,144)`, then
resumed at 144 for the 896-row batch-8 point. `open()` joined the three segments
as one fixed 1,040-row prefix. Host `144` opened the same root and returned the
same sample IDs and semantic/acoustic shapes across indexes 15/16 and 143/144,
so current cross-host snapshot reads work across segment boundaries.

| Batch | Samples | Provider sample/s | Wall sample/s | Loader sample/s | Peak allocated | Peak reserved | OOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 896 resumed | 60.6 | 30.9 | 197.5 | 5.23 GiB | 13.58 GiB | 0 |
| 16 | 896 resumed | 59.1 | 30.9 | 190.0 | 7.17 GiB | 19.80 GiB | 0 |
| 32 | 896 resumed | 55.8 | 29.3 | 174.6 | 10.61 GiB | 22.21 GiB | 0 |

The batch-8 window contained the longest maximum waveform of these three
points (209,664 samples versus 188,544 and 168,960), yet still used the least
memory and reached the highest provider throughput. The batch-8 recommendation
therefore survives the current-code rerun.

Batch 128 again OOMed and recovered as 64 + 64, publishing all 128 outputs.
AnyDataset `0f10ed2` fixes the associated performance accounting: the OOM event
reports one split after the first provider call, while worker/run summaries
report three attempted calls, 256 attempted samples, `oom_count=1`, and
`split_call_ratio=1/3`. The useful output rate for that recovery is 128 divided
by 4.42 provider seconds, about 29.0 sample/s; the logged provider service rate
uses all attempted samples and is therefore 57.9 sample/s.

The old canonical one-segment 10,000-row store is not a current integration
result. Its catalog has provider ID `audio-tokenizer-v1:93fb...`, while the
current pinned adapter resolves to `audio-tokenizer-v1:f15d...`; current code
correctly rejects it with a provenance mismatch. The compatible debug catalog
advanced to 3,984 rows over eight append-only segments.

`max_new_samples` and `commit_samples` must not be conflated. The first controls
one bounded producer run; the second controls publication segment size. With
the current batch-8 default, omitted `commit_samples` resolves to 1,024, so a
10,000-row run publishes nine 1,024-row snapshots plus a final 784-row tail.
Keep 10,000 as a reasonable producer budget, but retain the 1,024 snapshot
cadence for prompt `open_live()` visibility and bounded retries. Setting
`commit_samples=10_000` is only appropriate when delaying the first visible
prefix until the whole run completes is intentional.

Artifacts are under
`$DYNAMIC_HOME/debug/common-voice-longcat-current-smoke`; structured runtime
events are in `$ANYDATASET_HOME/logs/<run-id>/events.jsonl`.
