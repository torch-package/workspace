# Fudan Asset Registry

Last audited: 2026-08-11.

This registry separates assets used by current workspace loaders from staging and scratch outputs.
Consumer defaults should point only at **Published** assets.

## Published

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| LongCat BPE | `/mnt/pami202/zhuyin/bpe/longcat` | `vocab_1k`, `vocab_10k`, `vocab_100k` artifacts present | `zhuyin.audio_tokenizers.bpe("longcat", ...)` |
| Qwen-TTS speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid()` waveform variant |
| Qwen-TTS BiCodec tokenizer grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/bicodec/train_0_10000` | ready, `semantic/global`, manifest present | `qwen_tts.speaker_grid(tokenizer="bicodec")` |
| Qwen-TTS LongCat tokenizer grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/longcat/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid(tokenizer="longcat")` |
| WMT19 Qwen cycle-v1 translation speech | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train` | published growing prefixes for `zh-en` and `en-zh`; Fudan default | `translations(...).language(...).synthesize("qwen")` with `LOCATION=fudan` |

## Staging

| Asset | Path | Status | Promotion gate |
|---|---|---|---|
| Dynamic WMT19 producer outputs | `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/` | isolated benchmark stores and reports | never adopt by path alone; advance the source-owned `produce()` contract |
| WMT19 Qwen random-v2 translation speech | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b-random-speaker-v1/train` | legacy growing waveform plus `zh-en` BiCodec/GLM4 tokenizer jobs | select only with `qwen_lineage="random_v2"` or `WMT19_QWEN_SPEECH_LINEAGE=random_v2` |

## Scratch And Cache

| Asset | Path | Status | Rule |
|---|---|---|---|
| Qwen-TTS resume dirs | hidden `.resume` paths under Qwen dataset roots | job-local state | monitor/debug only; never expose through loader contracts |

## Missing Or Pending

| Asset | Expected path | Why it matters | Next action |
|---|---|---|---|
| WMT19 MOSS waveform view | `$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>` | source-owned speech view | produce with `WMT19(...).synthesize("moss").produce(...)` |
| WMT19 LongCat token view | `$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>` | aligned source-owned token view | produce after waveform with `.tokenize("longcat").produce(...)` |
| Qwen-TTS GLM4 tokenizer grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/glm4/train_0_10000` | new tokenizer resource | produce with `jobs/wmt19/qwen_tts/speaker_grid/glm4.sh`, then verify the manifest |
| WMT19 Qwen cycle-v1 BiCodec views | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/tokenizer/bicodec/branches/{zh-en,en-zh}` | required S2ST output-code view is absent | materialize readable committed prefixes with `translation_speech_tokenizer.sh` |
| WMT19 Qwen cycle-v1 GLM4 views | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/tokenizer/glm4/branches/{zh-en,en-zh}` | required S2ST input-code view is absent | materialize readable committed prefixes with `translation_speech_tokenizer.sh` |

## Promotion Rules

- Published assets live under the canonical logical root and match their declared loader contract;
  staging roots are never searched as compatibility fallbacks.
- Historical `/mnt/pami202/zhuyin/datasets/wmt19_tts/{base,longcat,...}` data may remain on disk,
  but workspace no longer registers, probes, builds or reads it.
- Qwen translation-speech lineage is a logical identity. `LOCATION=fudan` selects `cycle_v1`;
  other explicit locations select `random_v2`. A physical `root` override never changes lineage.
- The former flat Qwen-TTS roots were moved into the canonical `wmt19/qwen_tts/speaker_grid`
  hierarchy. The legacy BiCodec `semantic/acoustic` root is retained as the hidden
  `.bicodec-semantic-acoustic-20260810` rollback backup; it is not a loader fallback.

The public source-owned WMT19 chain defaults to
`WMT19().synthesize("cosyvoice3").tokenize(...)`; the rows above describe the
still-pending explicit legacy MOSS assets and their unchanged paths.
