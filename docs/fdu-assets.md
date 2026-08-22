# Fudan Asset Registry

Last audited: 2026-08-22.

This registry separates assets used by current workspace loaders from staging and scratch outputs.
Consumer defaults should point only at **Current Published** assets. **Legacy
Published** assets require an explicit lineage.
Paths in this registry are canonical logical paths; filesystem symlinks own any cross-NAS placement.

## Current Published

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| LongCat BPE | `/mnt/pami202/zhuyin/bpe/longcat` | `vocab_1k`, `vocab_10k`, `vocab_100k` artifacts present | `zhuyin.tokenizers.Artifact(...).load()` |
| Qwen-TTS speaker grid v1 | `/mnt/pami202/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000` | ready, manifest present | current `qwen_speaker_grid()` waveform read default |
| Qwen-TTS BiCodec tokenizer grid v1 | `/mnt/pami202/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/bicodec/train_0_10000` | ready, `semantic/global`, manifest present | current `qwen_speaker_grid(tokenizer="bicodec")` read default |
| Qwen-TTS LongCat tokenizer grid v1 | `/mnt/pami202/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/longcat/train_0_10000` | ready, manifest present | current `qwen_speaker_grid(tokenizer="longcat")` read default |
| WMT19 Qwen cycle-v3 translation speech | `/mnt/pami202/zhuyin/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/waveform/train` | published growing prefixes; vLLM-Omni production active | default `translations(...).direction(source=..., target=...).synthesize("qwen")` |
| UniST all-fields-nonempty-v2 selection | `/mnt/pami202/zhuyin/datasets/unist/all-fields-nonempty-v2/e0691e81bcd09002/{train,validation}` | Fudan local selections published; train 19,286,004 accepted / validation 10,349 accepted; Hub upload waits for official Hub write access, consumers may use `HF_ENDPOINT=https://hf-mirror.com` | `UniST(split=...).load()` |

## Legacy Published

These stores remain readable for rollback or reproduction. They are not current
consumer defaults, and every loader call must name its lineage explicitly.

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| WMT19 Qwen cycle-v1 translation speech | `/mnt/pami202/zhuyin/datasets/wmt19/machine_translation/qwen3-0.6b/branches/{direction}/text_to_speech/qwen/cycle-v1/waveform/train` | published legacy growing prefixes for `zh-en` and `en-zh`; canonical leaves link to old physical stores | explicit `synthesize("qwen", qwen_lineage="cycle_v1")` |
| WMT19 Qwen cycle-v1 BiCodec `zh-en` | `/mnt/pami202/zhuyin/datasets/wmt19/machine_translation/qwen3-0.6b/branches/zh-en/text_to_speech/qwen/cycle-v1/tokenizer/bicodec/train` | 3,521 committed aligned pairs | explicit `synthesize("qwen", qwen_lineage="cycle_v1").tokenize("bicodec").load()` |
| WMT19 Qwen cycle-v1 GLM4 `zh-en` | `/mnt/pami202/zhuyin/datasets/wmt19/machine_translation/qwen3-0.6b/branches/zh-en/text_to_speech/qwen/cycle-v1/tokenizer/glm4/train` | 3,521 committed aligned pairs | explicit `synthesize("qwen", qwen_lineage="cycle_v1").tokenize("glm4").load()` |

## Staging

| Asset | Path | Status | Promotion gate |
|---|---|---|---|
| Dynamic WMT19 producer outputs | `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/` | isolated benchmark stores and reports | never adopt by path alone; advance the source-owned `produce()` contract |
| WMT19 Qwen random-v2 translation speech | `/mnt/pami202/zhuyin/datasets/wmt19/machine_translation/qwen3-0.6b/branches/{direction}/text_to_speech/qwen/random-v2/waveform/train` | legacy growing waveform plus `zh-en` BiCodec/GLM4 tokenizer jobs | select only with `qwen_lineage="random_v2"` |

## Scratch And Cache

| Asset | Path | Status | Rule |
|---|---|---|---|
| Qwen-TTS resume dirs | hidden `.resume` paths under Qwen dataset roots | job-local state | monitor/debug only; never expose through loader contracts |
| UniST pinned Hugging Face source | `/mnt/pami202/zhuyin/anydataset/cache/sources/6c49530917473632` | revision `9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f`; 19,785,924 train rows; 71 GB source cache plus 29 GB shared Hub blobs; first/last canonical reads passed on 121 | consume through `zhuyin.datasets.unist.UniST`; cache paths are AnyDataset internals and must not enter callers |

## Missing Or Pending

| Asset | Expected path | Why it matters | Next action |
|---|---|---|---|
| WMT19 MOSS waveform view | `$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>` | source-owned speech view | produce with `WMT19(...).synthesize("moss").produce(...)` |
| WMT19 LongCat token view | `$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>` | aligned source-owned token view | produce after waveform with `.tokenize("longcat").produce(...)` |
| Qwen-TTS speaker grid v2 family | `$STATIC_HOME/datasets/wmt19/qwen_tts/speaker_grid/{waveform,tokenizer/<name>}/train_0_10000_v2_<digest>` | new production identity binds source filter, roles, speakers, provider and output | produce waveform first, then tokenizer/BPE siblings with the shared `--variant`; verify each manifest before changing loader defaults |
| Qwen-TTS GLM4 tokenizer grid v2 | `$STATIC_HOME/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/glm4/train_0_10000_v2_<digest>` | new tokenizer resource over the matching v2 waveform | produce with `jobs/wmt19/qwen_tts/speaker_grid/glm4.sh`, then verify the manifest |
| WMT19 native Qwen validation speech | `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation` | 3,981 paired source/target validation samples without generated translation; production is active through the old physical store | run `jobs/wmt19/qwen_tts/source_validation_speech.sh`, then verify sealed fixed read |

## Promotion Rules

- Published assets live under the canonical logical root and match their declared loader contract;
  staging roots are never searched as compatibility fallbacks.
- The unversioned-looking `train_0_10000` speaker-grid rows above are historical v1
  published stores and remain the loader defaults. New production jobs derive a
  `train_0_10000_v2_<digest>` variant and must not overwrite or relabel those v1 stores.
- Historical `/mnt/pami202/zhuyin/datasets/wmt19_tts/{base,longcat,...}` data may remain on disk,
  but workspace no longer registers, probes, builds or reads it.
- Qwen translation-speech lineage is a logical identity independent of `LOCATION`. The resource
  default is selected-input vLLM-Omni `cycle_v3`; PyTorch `cycle_v2`, `cycle_v1`, and `random_v2`
  remain explicit rollback or legacy choices.
  Shared environment setup does not choose a lineage, and a physical `root` override never changes it.
- The former flat Qwen-TTS roots were moved into the canonical `wmt19/qwen_tts/speaker_grid`
  hierarchy. The legacy BiCodec `semantic/acoustic` root is retained as the hidden
  `.bicodec-semantic-acoustic-20260810` rollback backup; it is not a loader fallback.

The public source-owned WMT19 chain defaults to
`WMT19().synthesize("cosyvoice3").tokenize(...)`; the rows above describe the
still-pending explicit legacy MOSS assets and their unchanged paths.
