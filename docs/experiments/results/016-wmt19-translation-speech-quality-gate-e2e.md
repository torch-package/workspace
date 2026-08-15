# WMT19 Translation Speech Quality Gate E2E

## Outcome

The first bidirectional 1,000-row WMT19 translation-to-speech quality-gate
prefix completed on Fudan `145`. Both Qwen `cycle_v1` speech branches completed
1,000 reusable speech-quality decisions, and both LongCat physical tokenizer
stores resumed from 16 to 1,000 committed pairs. The public quality-gated
consumer path then read 694 `zh-en` and 709 `en-zh` pairs without materializing
new audio or tokens.

This is a prefix validation, not a sealed corpus result. Physical waveform and
token production deliberately covers a larger, growing store than the consumer
selection. The consumer reads the intersection of the model-v2 translation
selection and speech-quality `accept` decisions; it must not be compared
directly with either physical store length or the audit's accepted-decision
count.

## Scope And Provenance

- date: 2026-08-14;
- host: Fudan `145`;
- Workspace `f0a3c855`, AnyDataset `d384582`, AnyTrain `4965113`;
- provider: Qwen `cycle_v1`, speakers `vivian` and `ryan`;
- translation decision profile: `translation_quality`;
- audit profile: `speech_quality`, Python 3.12.13, Torch/TorchAudio
  `2.9.0+cu129`, TorchCodec `0.8.1`, FFmpeg `6.1.1`, Whisper `large-v3`, and
  UTMOS `utmos22_strong`;
- tokenizer profile: `longcat`, Python 3.12.13, Torch/TorchAudio
  `2.9.0+cu129`, TorchCodec `0.8.1`, FFmpeg `6.1.1`, and
  `longcat-audio-codec` `0.1.0`;
- isolated workflow root:
  `/mnt/pami202/zhuyin/dynamic/debug/wmt19-workflow-e2e-20260814`.

The audit remained offline. `ANYTRAIN_WHISPER_ROOT` reused the verified
`large-v3.pt`, while an isolated `TORCH_HOME` under the workflow root linked
the pinned UTMOS repository revision and checkpoint from the existing shared
cache. The repository checkout's Git HEAD was
`ed25eacbfa42b99156c36ebec67a733b5dbb9b79`; no model or executable code was
downloaded during the run.

At audit launch, the public model-v2 `open_live()` reader exposed 1,844
`zh-en` and 1,721 `en-zh` accepts. Its growing decision catalogs had completed
2,048 and 2,027 rows respectively. Those are translation-decision observations,
not the later speech audit or tokenizer counts.

## Speech Audit

Each branch audited exactly the requested 1,000 model-v2-selected speech
pairs. The audit rule used `min_chrf=50`, `min_utmos=2.8`, and a maximum of
four seconds per text unit. It wrote reusable decisions with the
`wmt19_translation_speech_quality_v1` rule identity.

| Direction | Completed | Accept | Reject | Source WER / chrF / UTMOS | Target WER / chrF / UTMOS |
| --- | ---: | ---: | ---: | --- | --- |
| zh-en | 1,000 | 769 | 231 | 0.429 / 94.342 / 3.311 | 0.055 / 97.113 / 4.299 |
| en-zh | 1,000 | 826 | 174 | 0.336 / 94.511 / 3.430 | 0.056 / 97.171 / 4.316 |

Source-side UTMOS is the dominant rejection signal: it occurred 206 times for
`zh-en` and 150 times for `en-zh`. The remaining recorded flags were source
chrF low (18/20), source duration-per-text-unit high (1/2), target chrF low
(11/13), target UTMOS low (10/4), and one `zh-en` target-duration flag. The
summary retains the full BLEU, chrF, WER, UTMOS, and duration distributions for
both roles rather than treating these prefix means as corpus-wide estimates.

## Physical Token Prefix

LongCat resumed each physical store at 16 pairs and committed 984 new pairs.
Both runs used batch 8, eight reader workers, prefetch 2, and one writer.
The exact stores are
`/mnt/pami201/zhuyin/dynamic/debug/wmt19-workflow-e2e-20260814/tokens/{zh-en,en-zh}`.

| Direction | Speech physical universe | Token store before -> after | Elapsed | Consumer quality selection |
| --- | ---: | ---: | ---: | ---: |
| zh-en | 3,521 | 16 -> 1,000 | 168.94 s | 694 |
| en-zh | 2,433 | 16 -> 1,000 | 169.19 s | 709 |

The 3,521/2,433 values are currently available speech rows, while 1,000 is the
physical LongCat prefix. The 694/709 consumer counts are the read-time
model-v2-and-speech-quality-accept intersection inside that prefix. In
particular, they are not errors relative to the audit's 769/826 accepted rows:
the physical tokenizer prefix and the model-v2 selection have different
boundaries by design.

## Consumer Closure

The closure used the public read chain
`translations().direction(...).synthesize("qwen").quality().tokenize("longcat")`.
It exercised the model-v2 decision `open_live()` reader and the fixed
quality-gated LongCat `load()` reader across physical segment boundaries 15 and
16. Both source and target waveforms decoded to the canonical 24 kHz contract.

Every inspected LongCat role exposed `torch.int64` codes with semantic shape
`[T, 1]` and acoustic shape `[T, 3]`; sample IDs remained aligned between the
speech and token views. The first and final selected IDs proved that selection
can skip rejected physical rows without changing the physical token identity:
the `zh-en` reader began at `spec:879e8ef5593c90d4:1` and ended at
`spec:879e8ef5593c90d4:997`; the `en-zh` reader began at suffix `:0` and ended
at suffix `:999`.

## Validation

A store-backed integration test now covers the same public fixed-load
contract with two committed segments. It proves that physical LongCat
production remains complete while the quality reader returns only the accepted
sample and preserves the canonical source/target token shapes and sample ID.
The local validation result was `630 passed`; repository-wide Ruff and
BasedPyright both completed with zero findings, and `git diff --check` passed.

## Evidence

All evidence is under
`/mnt/pami202/zhuyin/dynamic/debug/wmt19-workflow-e2e-20260814`:

- speech audit summary:
  `speech-audit/resources-5f5e93326497a813/summary.json`, SHA-256
  `65a0613cae7c45de8a3d94b1d67ef9574d77e6340ce0ff132d69793dba0ae78c`;
- LongCat reports: `longcat-zh-en-1000.json`, SHA-256
  `368e021b9b2855ad43222ce61293fdb74778e3d6ec8a29f4250a0e61fc4b47ee`,
  and `longcat-en-zh-1000.json`, SHA-256
  `2e362f8355e7ec03a77a894ca369dd75929667eea72901c5d10cdfb153d86695`;
- consumer closure: `consumer-closure.json`, SHA-256
  `135011806a3a5c1b0702c9f748734dc0f1cd485e534052faef36cfc9af81deb3`;
- installed profile manifests:
  `/mnt/pami201/zhuyin/dynamic/envs/py312-cu129-speech-quality/conda/.workspace-environment.json`
  and
  `/mnt/pami201/zhuyin/dynamic/envs/py312-cu129-longcat/conda/.workspace-environment.json`.

The reports are debug artifacts rather than published dataset state. Canonical
translation, speech, decision, and tokenizer stores remain under their normal
`STATIC_HOME` locations and continue to grow with their producers.
