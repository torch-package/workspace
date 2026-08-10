# S2ST generated quality-gate smoke

## Outcome

The first real two-language S2ST quality-gate chain completed on Fudan `144`:

```text
WMT19 model_v2 source
-> Qwen translation
-> translation quality decisions
-> Qwen TTS
-> speech quality decisions
```

The run published two stable pairs, one `zh->en` and one `en->zh`. Translation
quality accepted both pairs. Speech quality rejected both pairs with the
recorded reason `target_chrf_low`; the decision indexes, labels, reason flags
and metrics remain readable from the immutable filter generations. No sample
landed in the `review` partition in this two-row smoke.
Follow-up ASR and a paired-seed TTS probe showed that the English waveform
failure is reproducible when this short year question is passed to Qwen as raw
digits; it is not only a numeric text-normalization false rejection.

## Setup

- Date: 2026-08-09 to 2026-08-10
- Host: Fudan `144`, NVIDIA RTX 4090 24 GiB
- Generation revisions: workspace `176d2a5`, AnyDataset `676a7f7`
- Post-run provider revisions: workspace `b7486e6`, AnyDataset `2cf7b26`
- Runtime: `$DYNAMIC_HOME/envs/py312-cu129/venv/bin/python`
- Run root:
  `$DYNAMIC_HOME/debug/s2st-quality-gate-smoke/20260809-2174481-two-languages`
- Source slots: `wmt19-zh-model-v2` and `wmt19-en-model-v2`, one source family
  from each committed WMT19 `model_v2` decision prefix
- Translator: Qwen3 0.6B
- TTS: Qwen3 CustomVoice 1.7B, speaker `vivian`

## Published stages

| Stage | Rows | Result | Placement | Peak allocated |
| --- | ---: | --- | --- | ---: |
| source | 2 | two source families and two pair records | CPU | - |
| translation | 2 | complete source/target text pairs | GPU6 | about 1.50 GiB |
| translation filter | 2 | 2 accept, 0 review, 0 reject | CPU | - |
| speech | 2 | four source/target waveforms | GPU6 | about 4.35 GiB |
| speech filter | 2 | 0 accept, 0 review, 2 reject | CPU | - |

The representative rejected speech row recorded these audit metrics:

| Role | chrF | WER | UTMOS |
| --- | ---: | ---: | ---: |
| source | 100.000000 | 0.000000 | 4.255480 |
| target | 9.337105 | 1.666667 | 4.396379 |

The rejection is driven by target ASR/text agreement, not MOS. This smoke is
too small to estimate label frequencies or establish a quality threshold.

## Preview audit

The committed TTS store was opened without rerunning generation and exported
four WAV files plus a JSON manifest. The two text pairs are:

```text
1929年还是1989年? -> 1929 or 1989?
1929 or 1989? -> 1929 或 1989？
```

The preview manifest records sample rate, frame count, duration, peak and RMS
for every source/target waveform. All five files were copied to
`/private/tmp/s2st-quality-gate-smoke-20260809-2174481-two-languages/previews`
through a temporary HTTP server after the SSH data channel reset. Local and
remote SHA-256 values match for every file, and the temporary server was
stopped after verification.

## English numeric TTS follow-up

A forced-English Whisper large-v3 transcription confirmed that the committed
English source waveform was not merely penalized by a text-normalization
mismatch. Its hypothesis began with `19292` and then continued with unrelated
romanized syllables, while the Chinese source control transcribed exactly as
`1929年还是1989年`.

A controlled in-memory probe on Fudan `145` then changed only the TTS input
text. It used the same Qwen3 CustomVoice model revision
`0c0e3051f131929182e2c023b9537f8b1c68adfe`, speaker `vivian`, model language
`English`, `batch_size=1`, `max_new_tokens=96` and `temperature=0.7`. Each
condition was generated independently with paired Torch seeds `17`, `29` and
`43`, then transcribed with forced-English Whisper large-v3:

| TTS input | Seed 17 ASR | Seed 29 ASR | Seed 43 ASR |
| --- | --- | --- | --- |
| `1929 or 1989?` | `You want a minor 1690?` | `1629 dial or 9099.` | `一到二九 or 一到八九` |
| `nineteen twenty-nine or nineteen eighty-nine?` | `1929 or 1989` | `1929 or 1989?` | `1929 or 1989` |
| `the weather is nice today.` | exact | exact | exact |

For this short numeric phrase and voice configuration, raw digits caused an
incorrect synthesis in all three trials. Spelling the years out produced the
intended speech in all three trials, and the plain-English control shows that
the failure is not a general inability of `vivian` to synthesize English.

This also separates two issues. TTS-facing English number verbalization can
fix synthesis while the logical text remains `1929 or 1989?`. Whisper normally
canonicalizes the correctly spoken years back to digits; comparing that ASR
output against a written-out reference produced WER `0.8` and chrF `1.5597`
with the current text evaluator. Replacing the logical reference with written
number words would therefore create a separate false rejection. The probe did
not write a new S2ST snapshot.

## Provider migration validation

The local AnyDataset provider/materializer changes passed `979` tests plus
`317` subtests, Ruff and BasedPyright. Workspace S2ST/tokenization regression
coverage passed `86` tests. After fast-forwarding `144` to workspace `b7486e6`
and AnyDataset `2cf7b26`, the remote focused suites passed `60` workspace tests
and `18` AnyDataset tests.

The new canonical translation boundary was then exercised with the real Qwen
backend without writing a new dataset. `TranslationProvider` translated the
existing Chinese smoke sentence to `1929 or 1989?` and returned target language
`Lang.EN`. A first manual launch omitted the Fudan `HF_ENDPOINT` job setting
and correctly failed while Transformers tried to reach unavailable
`huggingface.co`; repeating with the actual job environment completed in
36.8 seconds.

The existing run reopened under the new revisions with two source rows, two
translation rows and two speech rows. Both decision generations still report
complete `2/2` coverage; accepted counts remain translation `2` and speech `0`.

## Limitation

All eight GPUs already held about 17-18 GiB from unrelated training. The GPU
speech-quality attempt OOMed while loading Whisper/UTMOS, so the successful
functional speech filter ran on CPU. This validates persistence, decision
metrics, selection and preview behavior, but it does not establish a clean-GPU
memory requirement or throughput recommendation for the speech-quality stage.
The numeric follow-up covers one English phrase, one Qwen model revision, one
speaker and three paired seeds. It establishes a reproducible cause for this
sample, not a universal claim about every digit-bearing English sentence or
Qwen voice.
