# Fudan Asset Registry

Last audited: 2026-08-02.

This registry separates assets that workspace loaders or archival workflows may rely on from
staging and scratch outputs. Consumer defaults should point only at **Published** assets.
`filter-cache/` is build cache, not a published selection; a filter becomes consumable only after
it is published under `selections/`.

## Published

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| WMT19 TTS base | `/mnt/pami202/zhuyin/datasets/wmt19_tts/base` | ready, `samples.parquet` present | archival `scripts.wmt19_tts` workflows via the private prepared-store adapter |
| WMT19 TTS LongCat | `/mnt/pami202/zhuyin/datasets/wmt19_tts/longcat` | ready, `samples.parquet` present | archival LongCat/BPE workflows via the private adapter |
| WMT19 TTS DAC | `/mnt/pami202/zhuyin/datasets/wmt19_tts/dac` | ready, `samples.parquet` present | archival DAC workflow via the private adapter |
| WMT19 TTS UniCodec | `/mnt/pami202/zhuyin/datasets/wmt19_tts/unicodec` | ready, `samples.parquet` present | archival UniCodec workflow via the private adapter |
| LongCat BPE | `/mnt/pami202/zhuyin/bpe/longcat` | `vocab_1k`, `vocab_10k`, `vocab_100k` artifacts present | `codec_bpe_path(root=...)` with LongCat artifact names |
| Qwen-TTS speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19_qwen_tts_speaker_grid/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid()` waveform variant |
| Qwen-TTS BiCodec speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19_qwen_tts_speaker_grid_bicodec/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid(codec="bicodec")` |
| Qwen-TTS LongCat speaker grid | `/mnt/pami201/zhuyin/datasets/wmt19_qwen_tts_speaker_grid_longcat/train_0_10000` | ready, manifest present | `qwen_tts.speaker_grid(codec="longcat")` |

## Staging

| Asset | Path | Status | Promotion gate |
|---|---|---|---|
| Stable Codec 400bps store | `/mnt/pami202/zhuyin/datasets/stable-stage1-data-20260728/stable-1x46656_400bps` | ready, `samples.parquet` present | materialize or copy into canonical `wmt19_tts/stable-1x46656_400bps` with matching ready manifest |
| Stable Codec staging base | `/mnt/pami202/zhuyin/datasets/stable-stage1-data-20260728/base` | ready, `samples.parquet` present | keep as staging input; do not make loaders search this root |
| WMT19 500k chunk base | `/mnt/pami201/zhuyin/datasets/wmt19_tts_chunks_500k_schema3/chunk-000000/base` | ready, 10,000-sample smoke verified | keep as chunked production/staging input, not default canonical root |

## Scratch And Cache

| Asset | Path | Status | Rule |
|---|---|---|---|
| WMT19 filter cache | `/mnt/pami202/zhuyin/datasets/wmt19_tts/filter-cache` | legacy 1k generations for `/mnt/pami202/zhuyin/datasets/wmt19-tts-longcat/with-audio`; old rule names/labels | do not publish to canonical `selections/`; rerun/audit the current `scripts.wmt19_tts.filter speech-translation` cache first |
| WMT19 reports | `/mnt/pami202/zhuyin/datasets/wmt19_tts/reports` | prepare summaries present | audit evidence only; not a dataset contract |
| Qwen-TTS resume dirs | hidden `.resume` paths under Qwen dataset roots | job-local state | monitor/debug only; never expose through loader contracts |

## Missing Or Pending

| Asset | Expected path | Why it matters | Next action |
|---|---|---|---|
| Published speech/translation selection | `/mnt/pami202/zhuyin/datasets/wmt19_tts/selections/base/speech_translation_v1/train` | required only by archival prepared-store replays that request this revision | after current filter counts/metrics are audited, publish the final ready cache with `python -m scripts.wmt19_tts.filter speech-translation --publish-revision speech_translation_v1 --publish-cache-path "$FINAL_CACHE_PATH"` |
| Canonical Stable Codec 400bps store | `/mnt/pami202/zhuyin/datasets/wmt19_tts/stable-1x46656_400bps` | expected archival sibling selected by quantizer preset | promote the staging store or rerun `scripts.wmt19_tts.codec_view stable` into canonical root |
| Stable Codec BPE | `/mnt/pami202/zhuyin/bpe/stable_codec/vocab_100k_minfreq_0_maxlen_none_codes_46656` | Stable Codec tokenizer loader/docs refer to this artifact namespace | train after canonical Stable Codec store is published |

## Promotion Rules

- Published assets live under the canonical logical root and match their declared public-loader or
  archival-workflow contract; staging roots are never searched as compatibility fallbacks.
- Selection publication is a separate step from filtering: filter jobs write
  cache and reports, then `--publish-revision --publish-cache-path ...` reads
  one audited ready cache and writes immutable `indices.json`, `manifest.json`,
  and `.ready` under `selections/`.
- Existing `stable/` under the canonical WMT19 root is legacy native-FSQ output.
  Do not make the private prepared-store adapter fall back to it; publish the quantizer-named
  `stable-1x46656_400bps/` store for archival consumers instead.

The public source-owned WMT19 chain is `WMT19().synthesize("moss").tokenize(...)`. It uses
`wmt19/moss_tts/{waveform,<tokenizer>}/<split>` stores and never searches this historical
`wmt19_tts/{base,...}` registry as a compatibility source.
