# Fudan Asset Registry

Last audited: 2026-08-07.

This registry separates assets used by current workspace loaders from staging and scratch outputs.
Consumer defaults should point only at **Published** assets.

## Published

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| LongCat BPE | `/mnt/pami202/zhuyin/bpe/longcat` | `vocab_1k`, `vocab_10k`, `vocab_100k` artifacts present | `codec_bpe_path(root=...)` with LongCat artifact names |
| Qwen-TTS speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid()` waveform variant |
| Qwen-TTS BiCodec speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/codec/bicodec/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid(codec="bicodec")` |
| Qwen-TTS LongCat speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/codec/longcat/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid(codec="longcat")` |

## Staging

| Asset | Path | Status | Promotion gate |
|---|---|---|---|
| Dynamic WMT19 producer outputs | `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/` | isolated benchmark stores and reports | never promote by path alone; publish through the source-owned `produce()` contract |

## Scratch And Cache

| Asset | Path | Status | Rule |
|---|---|---|---|
| Qwen-TTS resume dirs | hidden `.resume` paths under Qwen dataset roots | job-local state | monitor/debug only; never expose through loader contracts |

## Missing Or Pending

| Asset | Expected path | Why it matters | Next action |
|---|---|---|---|
| WMT19 MOSS waveform snapshots | `$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>` | source-owned speech view | produce with `WMT19(...).synthesize("moss").produce(...)` |
| WMT19 LongCat token snapshots | `$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>` | aligned source-owned token view | produce after waveform with `.tokenize("longcat").produce(...)` |

## Promotion Rules

- Published assets live under the canonical logical root and match their declared loader contract;
  staging roots are never searched as compatibility fallbacks.
- Historical `/mnt/pami202/zhuyin/datasets/wmt19_tts/{base,longcat,...}` data may remain on disk,
  but workspace no longer registers, probes, builds or reads it.

The public source-owned WMT19 chain is `WMT19().synthesize("moss").tokenize(...)`. It uses
`wmt19/moss_tts/{waveform,<tokenizer>}/<split>` stores exclusively.
