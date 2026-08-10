# WMT19 Translation Speech Performance

## Outcome

Encoding correction: the files produced during this benchmark were Ogg/FLAC,
not Ogg/Opus. TorchAudio 2.9 delegated writes to TorchCodec, which ignored the
requested `format="ogg"` and `encoding="OPUS"`; their payloads contain the
`fLaC` marker instead of `OpusHead`. The generation throughput, GPU memory and
audio-duration measurements below remain valid because they measure the same
Qwen waveforms. File-size and codec-efficiency conclusions do not, and the live
reader rows measure legacy Ogg/FLAC decode performance.

The corrected v2 provider uses PyAV's explicit `libopus` encoder at 64 kbps,
stores `.opus` payloads, and resamples Opus's 48 kHz decoded waveform back to
Qwen's public 24 kHz contract. Its provider identity differs from v1 so a
writer cannot append corrected Opus payloads to a legacy Ogg/FLAC store.

On one otherwise idle Fudan `145` RTX 4090 D (24,564 MiB), the largest tested
successful fixed Qwen-TTS pair batch was 16. It reached 23,915 MiB in the
same-prefix control, leaving only 649 MiB. A requested batch of 32 OOMed and
was correctly retried as `16 + 16`; all 32 pairs were committed atomically.

Use these production starting parameters on a dedicated 24 GiB card:

```text
batch_size=16
num_workers=0
write_workers=1
fragment_samples=64
```

Keep the materializer OOM split enabled. Use batch 8 instead when the card is
shared or avoiding the OOM path matters more than the last roughly 5% of
normalized throughput. Do not use batch 32 as a stable 24 GiB setting: one
successful recovered run is evidence for fallback correctness, not evidence
that the requested batch fits.

The provider is the bottleneck. It occupied 92%-96% of wall time in the
64-pair runs. Reader service was 98-275 pair/s and writer service was 80-132
pair/s, while the provider completed only 0.09-0.17 pair/s. Increasing loader
or writer concurrency is therefore not a useful next optimization for this
workload.

## Cost-Aware Follow-Up

The follow-up ran sequentially on Fudan `145 / GPU6`, an RTX 4090 D with
24,564 MiB. A fresh preflight showed 18 MiB allocated and 0% utilization, and
the card returned to that state between runs. The first 64 zh-en text pairs
were verified identical across the two isolated stores. Their pair costs were
12--72 prompt tokens, with a 37.75 mean and 2,416 total; each cost is the larger
of the source-role and target-role Qwen assistant prompt lengths.

| Planner | Requested batch | Realized batches | Audio seconds | Codec-token equivalent | Provider seconds | Wall seconds | Valid audio x realtime | Codec eq. token/s | Peak total VRAM | Mean GPU util. | OOM |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 16 | `16,16,16,16` (mean 16.0) | 1,477.52 | 17,733 | 384.64 | 497.53 | 2.97x | 35.64 | 22,435 MiB | 15.74% | 0 |
| Cost-aware, budget 800 | 32 | `1,25,1,1,20,9,6,1` (mean 8.0) | 1,546.40 | 18,559 | 748.25 | 777.85 | 1.99x | 23.86 | 23,115 MiB | 16.86% | 0 |

Budget 800 is not a better 24 GiB production default. It doubled provider
calls, increased wall time by 56.3%, and reduced codec-equivalent throughput by
33.1%. The cost-aware run generated 4.7% more audio, but normalization does not
close the gap. It also contained one 93.92-second sampled output versus a
30.24-second maximum in the fixed run; that tail contributed a 247.96-second
provider call and raised peak memory by 680 MiB despite the smaller mean batch.

Prompt length is therefore useful for constraining input-side work, but it
does not predict Qwen's sampled output length closely enough to replace the OOM
fallback or improve this prefix at budget 800. Keep fixed `batch_size=16` as
the clean-card 24 GiB starting point. The cost path remains available for
explicit experiments, but should not be enabled by default from this result.

Host selection was rechecked before the successful run. `121` still timed out
during the SSH banner; `124` and `125` also timed out. The empty cards on `122`
were RTX 2080 Ti devices, and a one-row real smoke reached Qwen generation but
failed because the pinned FlashAttention2 runtime requires Ampere or newer.
`144` remained heavily occupied. A later `145` snapshot exposed idle GPUs 6
and 7, which allowed this uncontended comparison.

## MOSS Capacity and Comparison Probe

The unified translation-speech resource at Workspace `881a36b` was probed with
MOSS-TTS v1.5 at its default `dtype="auto"`, SDPA attention, batch 1 and a
three-second source-waveform reference for the target. The source role was
generated without a reference. No dtype, sampling, generation-limit or
reference semantic was reduced to make the backend fit.

A clean Fudan `145` RTX 4090 D with 24,564 MiB loaded both the pinned MOSS model
and audio tokenizer, then OOMed during the first source generation. It committed
no waveform. This establishes that the default MOSS pair path does not fit a
24 GiB production card even at batch 1; batching fallback cannot help because
the failing batch is already a singleton.

Generic Hugging Face sharding is not a usable escape hatch for this checkpoint.
A two-device `device_map="balanced"` probe loaded the model and codec, then
failed on the first forward pass because the custom model's 32 extension
embeddings were split across devices while their sum requires one device:

```text
RuntimeError: Expected all tensors to be on the same device, but found at least
two devices, cuda:0 and cuda:1!
```

That probe used isolated debug storage below
`$DYNAMIC_HOME/debug/moss-tts-compare-20260810-145-gpu6/sharded-smoke-v3`.
It is failure evidence only, not a throughput result. Supporting runtime setup
also confirmed that the Transformers dynamic-module cache must contain the
pinned checkpoint's `tts_robust_normalizer_single_script.py`; the copied file
has SHA-256
`b7c1fab4fd7bdc8c779df99f6af310fd8cd0746b759db684bf147e0c182b3183`.

No uncontended 40 GiB card was available for a new production-quality MOSS
throughput run. When `121` was briefly reachable, its four A100-PCIE-40GB cards
already used 19,311, 19,076, 21,813 and 13,202 MiB. The only card with enough
remaining memory for the observed MOSS footprint was GPU3, and it was at 100%
utilization under unrelated jobs. Running there would only reproduce the
contention problem in the older lifecycle probe.

The current comparison boundary is therefore:

| Backend/result | Hardware and condition | Batch | Pairs | Measured interval | Pair/s | Valid audio realtime | Peak process/total VRAM | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen fixed | clean RTX 4090 D | 16 | 64 | 497.53 s wall | 0.1286 | 2.97x | 22,435 MiB total | Valid production reference |
| [MOSS historical lifecycle](004-wmt19-dynamic-view-performance.md) | contended A100 40GB | 1 | 4 | 101.27 s provider transform | 0.0395 | not recorded | 24,734 MiB process | Lower-bound lifecycle evidence only |
| MOSS current singleton | clean RTX 4090 D | 1 | 0 | first source generation | n/a | n/a | exceeds 24,564 MiB | OOM; unsupported on 24 GiB defaults |
| MOSS generic sharding | 2 x RTX 4090 D | 1 | 0 | first model forward | n/a | n/a | model loaded | Invalid placement; cross-device embedding error |

Qwen's 0.1286 pair/s is 3.26 times the historical MOSS transform pair rate,
even though the Qwen interval includes end-to-end materialization while the MOSS
interval isolates transform work. This is still not a clean model ranking:
the MOSS card was heavily contended, the hardware differs, Qwen used batch 16,
and the old MOSS run did not retain audio-duration totals for normalization.
The defensible conclusions are narrower: Qwen has a validated 24 GiB production
configuration; MOSS requires a clean card larger than 24 GiB; and a clean
8--16-pair A100/H100 batch-1 run is still required before quoting MOSS realtime
or codec-equivalent throughput.

## Concurrent Direction Runs

Both directions started together as independent processes. Each pair contains
two sequential Qwen-TTS text batches, one for the source role and one for the
target role. Throughput uses actual stored duration and token counts rather
than sample count as the primary unit.

| Direction | Requested batch | Pairs | Prompt tokens | 12 Hz codec-token equivalent | Audio seconds | Provider seconds | Wall seconds | Valid audio x realtime | Codec eq. token/s | Peak observed VRAM | OOM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zh-en | 8 | 64 | 4,578 | 17,738 | 1,478.00 | 649.50 | 678.03 | 2.18x | 26.16 | 17,400 MiB | 0 |
| en-zh | 16 | 64 | 4,423 | 15,914 | 1,326.08 | 339.00 | 367.44 | 3.61x | 43.31 | 22,936 MiB | 0 |

The two-direction critical path was 678.03 seconds for 128 pairs, 2,804.08
valid audio seconds and 33,652 codec-token equivalents. Aggregate throughput
was therefore 4.14x realtime audio and 49.63 codec-token equivalents/s.

The direction rows are not a strict batch-size A/B: en-zh produced 10.3% less
audio, and output tail lengths differ. They do establish that two independent
language branches can use different devices concurrently without store-lock
contention.

## Same-Prefix Batch Check

The first 32 zh-en pair identities and input texts were the same for the three
runs below. Qwen-TTS sampling was not seeded, so the generated workload still
varied: the batch-16 run emitted one 74.64-second target item, whereas the
other two runs had 24.00- and 25.84-second maxima. This is why audio seconds
and codec-token equivalents, rather than sample/s, remain the comparison
units.

| Requested batch | Actual execution | Codec-token equivalent | Audio seconds | Provider seconds | Wall seconds | Valid audio x realtime | Codec eq. token/s | VRAM evidence |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 4 batches of 8 | 8,891 | 740.80 | 323.51 | about 343 | 2.16x | 25.92 | 17,400 MiB peak in the 64-pair run |
| 16 | 2 batches of 16 | 9,708 | 809.12 | 326.11 | 355.83 | 2.27x | 27.28 | 23,915 MiB |
| 32 | OOM, then 16 + 16 | 8,914 | 742.88 | 285.64 | 313.53 | 2.37x | 28.43 | OOM; 22,357 MiB observed after splitting |

The recovered batch-32 point was 4.2% faster than the batch-16 control in
valid audio throughput, but that difference is within a single stochastic
tail sample and includes a failed allocation. Batch 16 is the maximum stable
measured request; batch 8 is the conservative setting with useful memory
headroom.

The batch-16 telemetry contained 322 approximately one-second samples. Across
the complete controller run, mean GPU utilization was 19.27%, mean board power
was 78.69 W, utilization peaked at 100%, and 9.63% of samples reported zero
utilization. Warm cached model setup took about 17-19 seconds. Autoregressive
Qwen generation, especially output-length tails, is the dominant compute
boundary.

## Token Accounting

Prompt tokens reconstruct the Qwen-TTS text prompt used by this runtime and
encode it with the pinned model tokenizer:

```text
<|im_start|>assistant
{text}<|im_end|>
<|im_start|>assistant
```

Each 64-pair run contains 128 text/audio items. The zh-en prompt lengths were
11-72 tokens with a 35.77 mean; en-zh was 11-70 with a 34.55 mean.

`codec-token equivalent` is `round(stored_audio_duration * 12)` per audio
item. It measures valid 12 Hz output work from the actual waveform but is not
an exact raw code count: the provider does not retain Qwen's generated codes.
The benchmark payloads were the legacy Ogg/FLAC files described above. The
exact equivalents were 17,738 for zh-en and 15,914 for en-zh.

Prompt length is a useful planning signal. Across the 128 audio items per
direction, prompt length versus codec-token equivalent had Pearson correlation
0.839 for zh-en and 0.902 for en-zh; Spearman correlation was 0.905 and 0.903.
The speech materializer now exposes that signal as an optional cost and memory
budget. The follow-up above shows that budget 800 did not reduce peak memory on
its stochastic prefix, so output sampling still requires the existing OOM
fallback.

### Configurable oldest-pending policy

The cost-aware materializer now accepts the typed AnyDataset `CostBatching`
configuration (`cost_aggregation`, `planning_window`, `max_padding_ratio`, and
`oldest_pending_policy`) while retaining ownership of sampler, collate, resume,
and distributed-tail behavior. `oldest_pending_policy` supports:

- `singleton`: the backward-compatible dense-prefix rule measured above;
- `include`: force the oldest pending record into a feasible filled batch;
- `defer`: keep the unconstrained throughput-first candidate, which may delay
  dense-prefix publication.

An offline planner replay used the exact 64 prompt costs from the GPU follow-up,
with budget 800, maximum 32 samples, planning window 256, sum aggregation, and
20% padding bound:

| Policy | Batch sizes | Batch costs | Batches | Mean samples/batch | Mean budget utilization |
| --- | --- | --- | ---: | ---: | ---: |
| `singleton` | 1, 25, 1, 1, 20, 9, 6, 1 | 21, 799, 51, 55, 798, 493, 127, 72 | 8 | 8.0 | 37.8% |
| `include` | 28, 20, 14, 2 | 784, 796, 697, 139 | 4 | 16.0 | 75.5% |
| `defer` | 25, 20, 11, 7, 1 | 799, 798, 599, 148, 72 | 5 | 12.8 | 60.4% |

`include` preserved index 0 in the first batch and removed the measured
singleton fragmentation on this replay. `defer` postponed index 0 until the
fourth batch and therefore is unsuitable when prompt dense-prefix publication
latency matters.

The same pair costs also give a prompt-padding proxy. Fixed batches of 16 have
1,552 padded prompt tokens of overhead, or 39.1% of padded work. `singleton`
reduces that to 410 and 14.5%; `include` uses 462 and 16.1%. Thus `include`
reduces this prefix's prompt-padding overhead by 70.2% relative to fixed 16,
while using four planned batches instead of `singleton`'s eight. It pays 52
more padded prompt tokens than `singleton` to avoid the singleton calls.

### Real `include` validation on constrained hardware

A subsequent end-to-end rerun confirmed the planner result on the exact first
64 zh-en rows. No suitable target card was available: repeated `121` SSH
attempts timed out during banner exchange, `125` timed out, every `144` card
already held 17.4--22.3 GiB, and the only low-memory `145` cards were running
the existing translation-filter jobs. No existing process was stopped.

The available `122 / GPU3` was an otherwise empty RTX 2080 Ti with 11,264 MiB.
Turing cannot run the pinned FlashAttention2 path, so this isolated debug run
used SDPA and a distinct debug provider identity. It is a correctness and
planner-execution probe, not a throughput A/B against the RTX 4090 D rows
above.

| Policy | Planned batches | Successful provider batches | OOM splits | Audio seconds | Codec-token equivalent | Provider seconds | Wall seconds | Valid audio x realtime | Codec eq. token/s | Peak total VRAM | Mean GPU util. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `include`, budget 800 | `28,20,14,2` | `14,14,10,10,7,7,2` | 3 | 1,436.32 | 17,233 | 1,262.47 | 1,299.21 | 1.11x | 13.26 | 10,817 MiB | 68.1% |

The real loader planned exactly four batches with mean size 16.0, 75.5% mean
budget utilization, and costs 784, 796, 697, and 139. The first three planned
batches exceeded this 11 GiB card's output-side memory and were recovered as
`28 -> 14 + 14`, `20 -> 10 + 10`, and `14 -> 7 + 7`; the final batch of two
fit directly. There were 10 attempted provider calls, including three failed
OOM attempts, and seven successful calls. All 64 rows were published in one
fragment with no sample loss.

Public-loader validation decoded all 128 audio items, confirmed finite mono
24 kHz waveforms, and matched every stored source/target text to the live
translation prefix. Total audio was 1,436.32 seconds, individual items ranged
from 1.04 to 34.80 seconds, and the ordered text payload hash was
`8fbc781a24964263c2a9cb6e2651d82f82ad0312a3dc85535f69e233cbc752cd`.

This validates `include` end to end and confirms that it removes the measured
singleton planner fragmentation. It does not establish a 24 GiB throughput
gain: the constrained card converted four planned calls into seven successful
provider calls, and the SDPA/Turing runtime is not comparable to the earlier
FlashAttention2/RTX 4090 D measurements. A clean 24 GiB-or-larger rerun remains
the gate for changing the production throughput recommendation; the same-card
rerun below completes that gate.

### Clean 24 GiB same-card A/B

The formal follow-up ran sequentially on an otherwise idle Fudan `145 / GPU6`,
an RTX 4090 D with 24,564 MiB. All cases used FlashAttention2, the exact first
64 zh-en rows, speaker seed 0, process RNG seed 20260810, independent stores,
and the same model/cache/runtime. A final warm fixed-16 control removes the
first run's cold-cache setup penalty.

| Planner | Realized batches | Audio seconds | Codec-token equivalent | Provider seconds | Wall seconds | Valid audio x realtime | Codec eq. token/s | Peak total VRAM | Mean GPU util. | OOM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 16, cold first run | `16,16,16,16` | 1,436.32 | 17,240 | 365.46 | 427.27 | 3.36x | 40.35 | 22,567 MiB | 16.22% | 0 |
| Fixed 16, warm control | `16,16,16,16` | 1,436.32 | 17,240 | 366.89 | 391.86 | 3.67x | 44.00 | 21,473 MiB | 18.68% | 0 |
| `singleton`, budget 800 | `1,25,1,1,20,9,6,1` | 1,501.76 | 18,024 | 608.97 | 633.89 | 2.37x | 28.43 | 24,073 MiB | 17.05% | 0 |
| `include`, budget 800 | `28,20,14,2` | 1,494.72 | 17,936 | 382.75 | 405.04 | 3.69x | 44.28 | 23,287 MiB | 17.40% | 0 |

`include` is the correct cost-aware policy for this route. It halved planned
and provider calls from eight to four, cut wall time by 36.1%, increased both
audio- and codec-normalized throughput by 55.8%, and reduced peak observed VRAM
by 786 MiB relative to `singleton`. Its generated audio workload was only 0.47%
smaller, so normalization is not hiding a material workload difference.

Cost-aware batching still does not beat the simple production default. Against
the warm fixed-16 control, `include` generated 4.07% more audio and took 3.36%
more wall time. Its normalized audio throughput was only 0.68% higher and its
provider-normalized throughput was 0.25% lower, which is practical parity in a
single stochastic run. It also used 1,814 MiB more peak observed VRAM, leaving
about 1.28 GiB of board headroom instead of fixed 16's 3.02 GiB.

Therefore keep fixed `batch_size=16` as the general clean-card 24 GiB starting
point. When this route explicitly enables `max_batch_memory=800`, use
`oldest_pending_policy=include`, not `singleton`: it preserves dense-prefix
publication without the singleton fragmentation penalty. The 70.2% prompt
padding reduction versus fixed 16 does not materially accelerate Qwen's
provider because sampled autoregressive output remains the dominant work.

Public-loader verification decoded all four stores. Every case contained 64
rows and 128 finite mono 24 kHz waveforms, and every stored text matched the
same translation prefix with ordered text hash
`8fbc781a24964263c2a9cb6e2651d82f82ad0312a3dc85535f69e233cbc752cd`.
The cold and warm fixed controls produced identical audio totals under the
shared seed; changing batch geometry still changed sampled output lengths, so
the normalized metrics above remain the comparison basis.

## Live Reader

A separate CPU process opened and batch-read both committed legacy Ogg/FLAC
branch fragments through the public `open_live()` waveform API:

| Direction | Open seconds | Pairs read | Audio items | Decode seconds | Pair/s | Valid audio seconds/read second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zh-en | 0.094 | 64 | 128 | 3.315 | 19.30 | 445.82 |
| en-zh | 0.033 | 64 | 128 | 1.049 | 61.01 | 1,264.13 |

The difference reflects file-cache and NAS state, so it is a range rather than
a direction claim. Even the slower pass was over 200 times the producer's pair
rate. Reader decode cannot backpressure one Qwen producer. The earlier live
smoke separately verified that readers already open at length 2 grow to length
3 after a new segment is committed in each direction.

At `fragment_samples=64`, the measured first-publication interval is roughly
6-11 minutes for these two workloads. Use 32 when lower live-read latency is
worth twice as many segment metadata entries; writer time was below 0.6 seconds
per fragment, so this is a metadata/latency choice rather than a compute one.

## Runtime and Evidence

- host/device: Fudan `145`, RTX 4090 D, 24,564 MiB;
- runtime: `py312-cu129/venv`, Python 3.12, Torch `2.9.0+cu129`, Transformers
  `4.57.3`, bfloat16, Flash Attention 2;
- model: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` revision
  `0c0e3051f131929182e2c023b9537f8b1c68adfe`;
- revisions: Workspace `8a5f67c`, AnyDataset `72509da`, AnyTrain `41cdbe73`;
- root: `$DYNAMIC_HOME/debug/wmt19-translation-speech-perf-20260810`;
- primary logs: `logs/zh-en-bs8.log`, `logs/en-zh-bs16.log`,
  `logs/zh-en-bs32.log`, and `logs/zh-en-bs16-control.log`;
- telemetry: `logs/memory-bs8-16.csv` and
  `logs/zh-en-bs16-control.telemetry.csv`.

The cost-aware follow-up used Workspace `6dfe640`, AnyDataset `19a6b05`, and
AnyTrain `41cdbe7`. Its artifacts are under
`$DYNAMIC_HOME/debug/wmt19-translation-speech-costs-20260810-145-gpu6`:

- reports: `reports/fixed-bs16.json` and
  `reports/cost-bs32-budget800.json`;
- logs: `logs/fixed-bs16.log` and `logs/cost-bs32-budget800.log`;
- approximately one-second device telemetry:
  `telemetry/fixed-bs16.csv` (434 samples) and
  `telemetry/cost-bs32-budget800.csv` (787 samples);
- isolated stores and staging roots: `stores/<run>` and `staging/<run>`.

The constrained real `include` validation used Fudan `122 / GPU3`, an RTX
2080 Ti (`sm75`), Python 3.12.12, Torch `2.9.0+cu129`, Transformers `4.57.3`,
and the same pinned Qwen model with a debug-only SDPA override. The long-lived
shared checkout was at Workspace `9f18ff4` when the process started; the
AnyDataset checkout contained the renamed include policy and had advanced to
`2e604e2` by result collection. Artifacts are under
`$DYNAMIC_HOME/debug/wmt19-translation-speech-include-20260810-122-gpu3-sdpa-full`:

- workflow report: `reports/include-bs32-budget800.json`;
- structured materializer summary: `anydataset-run/reports/materializer-run-summary-*.json`;
- log and one-second telemetry: `logs/include-bs32-budget800.log` and
  `telemetry/include-bs32-budget800.csv` (1,302 samples);
- validation helper and isolated store/staging roots: `validate.py`,
  `stores/include-bs32-budget800`, and `staging/include-bs32-budget800`.

The clean same-card A/B used Workspace `333240e`, AnyDataset `2e604e2`, RNG
seed 20260810, and Fudan `145 / GPU6`. Artifacts are under
`$DYNAMIC_HOME/debug/wmt19-translation-speech-include-ab-20260810-145-gpu6`:

- aggregate validation and metrics: `summary.json` and `analyze.py`;
- per-case workflow and structured materializer reports:
  `<case>/reports/workflow.json` and
  `<case>/anydataset-run/reports/materializer-run-summary-*.json`;
- per-case logs, one-second telemetry, stores and staging roots under
  `fixed-bs16`, `fixed-bs16-warm`, `singleton-bs32-budget800`, and
  `include-bs32-budget800`.

The isolated `py312-cu129-moss-tts` environment was not used because its Qwen
configuration currently fails on a missing `pad_token_id`; the shared
`py312-cu129/venv` path completed all real synthesis runs. The missing SoX
warning did not affect either the legacy TorchCodec Ogg/FLAC paths or the
corrected PyAV Opus run. MFU is not reported: this is inference materialization
and the provider does not expose a validated per-token FLOP count.
