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

Prompt length is a useful future planning signal. Across the 128 audio items
per direction, prompt length versus codec-token equivalent had Pearson
correlation 0.839 for zh-en and 0.902 for en-zh; Spearman correlation was
0.905 and 0.903. Exposing a prompt-length cost and memory budget through the
speech materializer should reduce risky batches, but output sampling still
requires the existing OOM fallback.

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

The isolated `py312-cu129-moss-tts` environment was not used because its Qwen
configuration currently fails on a missing `pad_token_id`; the shared
`py312-cu129/venv` path completed all real synthesis runs. The missing SoX
warning did not affect the legacy TorchCodec Ogg/FLAC writes or reads. MFU is not reported:
this is inference materialization and the provider does not expose a validated
per-token FLOP count.
