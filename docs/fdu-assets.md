# Fudan Asset Registry

Last audited: 2026-09-07.

This registry separates assets used by current workspace loaders from staging and scratch outputs.
Consumer defaults should point only at **Current Published** assets. **Legacy
Published** assets require an explicit lineage.
Paths in this registry are canonical logical paths; filesystem symlinks own any cross-NAS placement.
Roots other than `${STATIC_HOME}` / `${DYNAMIC_HOME}` (`/mnt/pami201`, `/mnt/pami14`, `/mnt/pami23`)
are **historical roots** kept for cleanup provenance only; they are not part of the location
declaration and consumers must not reference them.

## Current Published

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| LongCat BPE | `${STATIC_HOME}/bpe/longcat` | `vocab_1k`, `vocab_10k`, `vocab_100k` artifacts present | `zhuyin.tokenizers.Artifact(...).load()` |
| Qwen-TTS speaker grid v1 | `${STATIC_HOME}/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000` | ready, manifest present | current `qwen_speaker_grid()` waveform read default |
| Qwen-TTS BiCodec tokenizer grid v1 | `${STATIC_HOME}/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/bicodec/train_0_10000` | ready, `semantic/global`, manifest present | current `qwen_speaker_grid(tokenizer="bicodec")` read default |
| Qwen-TTS LongCat tokenizer grid v1 | `${STATIC_HOME}/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/longcat/train_0_10000` | ready, manifest present | current `qwen_speaker_grid(tokenizer="longcat")` read default |
| WMT19 Qwen cycle-v3 translation speech | `${STATIC_HOME}/datasets/wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1/branches/{direction}/text_to_speech/qwen/cycle-v3/waveform/train` | published growing prefixes; vLLM-Omni production active | default `translations(...).direction(source=..., target=...).synthesize("qwen")` |
| UniST all-fields-nonempty-v2 selection | `${STATIC_HOME}/datasets/unist/all-fields-nonempty-v2/e0691e81bcd09002/{train,validation}` | Fudan selections verified; release asset `unist-filter-all-fields-nonempty-v2` is the distribution target | `UniST(split=...).load()` |

## 论文第二至第四章研究输入（2026-09-07 审计）

这些实体已在复旦共享盘存在，但对应仓库尚未完成 loader 发布；训练入口在发布 manifest 前不得直接扫描物理目录。

| 章节/用途 | 逻辑入口 | 审计摘要 | 状态 |
|---|---|---|---|
| 第二章 BTPAB | `${STATIC_HOME}/datasets/btpab` | 31 train + 18 test 配对；4ch AmbiX/2ch binaural；48 kHz、16-bit；配对完整 | 可作为主实验输入，待 manifest gate |
| 第二章 A2B 补实验 | `${STATIC_HOME}/datasets/a2b` | 本地 442 对：10 阶 MK128 R1/R2 共 286 对、128 路、约 1.283 TB；2 阶 OctoMic 156 对、8 路、约 32 GB；均为 48 kHz 原始设备通道，不是标准 ACN/SN3D 系数 | 已有 2/10 阶；官方 4 阶 MK32 约 72 GB 未下载；优先统一为 FOA，不复制原始集 |
| 第三章 MUSDB18HQ | `${STATIC_HOME}/datasets/musdb18hq` | 100/50 train/test tracks，500/250 stems，44.1 kHz stereo，约 51 GB | 可作为主实验输入 |
| 第三/四章 RawStems | `${STATIC_HOME}/datasets/rawstems` | snapshot `20955e2d6906416aa3d511eab5f1b55ed53bddb3`；展开训练目录约 588，论文约 560 需 manifest 固定筛选 | 已有，禁止再次解压 |
| 第四章 AudioSet | `${STATIC_HOME}/datasets/audioset` | 约 57 GB；30,098 train + 7,525 validation；约 10 s、16 kHz、mono WAV | 已有，manifest 仍需逐项核验 |
| 第四章 DAPS | `${STATIC_HOME}/datasets/daps` | 约 21 GB；clean/cleanraw/produced 各 200；clean 样例 44.1 kHz mono | 已有 |

## Staging 与容量审计

| 资产 | 路径 | 状态 |
|---|---|---|
| BTPAB manifest | `${DYNAMIC_HOME}/debug/binaural_rendering/staging/btpab-20260907/btpab_manifest.json` | 49 rows；SHA256 `577b2e3ba5616840e197f70c4ede0c6148ef6c817b56701fc4002c454cf7ef51` |
| A2B summary | `${DYNAMIC_HOME}/debug/binaural_rendering/staging/a2b-20260907-summary.json` | 442 rows；SHA256 `165bad0f6ab6bd52fd04735f76a7be7677a09fa08192b74f6ebaaa34a78a6052`；发布前补上 286 个 MK128 与 156 个 OctoMic 的表示 metadata |
| SADIE II D1/KU100 | `${DYNAMIC_HOME}/debug/binaural_rendering/staging/sadie-ii-v2.2-d1` | Zenodo `12092466`；zip MD5 `4850c1eb8e63e2d4f605edcdb4d5c883`；仅 staging，许可证与映射 gate 未完成 |

2026-09-07 `df -hPT` 审计的可用空间约为：`pami14` 256 GB、`pami201` 227 GB、`pami202` 188 GB、`pami23` 44 GB、`pami203` 165 GB。所有共享盘接近满载；不得复制已有大型数据集，也不得在原始目录生成派生缓存。若发现缺失样本，先记录来源、许可、URL/ID、缺失原因和校验摘要，再在下载/解压前复核空间。

### 清理记录（2026-09-07）

| 等级 | 路径/对象 | 可释放空间 | 判定与删除门禁 |
|---|---|---:|---|
| 已删除 | `${STATIC_HOME}/huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/blobs/*.incomplete` | 约 20.0 GB | 4 个遗留不完整分片；已确认无下载进程后删除 |
| 已删除 | `${STATIC_HOME}/huggingface/hub/datasets--cmots--UniST/blobs/*.incomplete` | 0.10 GB | 遗留不完整分片；已删除 |
| 已删除 | `/mnt/pami14/zhuyin/dataset/musdb18hq/musdb18hq.zip` | 22.66 GB | 展开集保留，原始压缩包已删除 |
| B | `/mnt/pami14/zhuyin/dataset/rawstems/blobs/<7 zip blobs>` | 约 84.3 GB | 展开 train/test 已存在，但 snapshot 符号链接仍指向这些 blob；先发布独立 manifest、确认无需 archive 回滚，再连同失效 snapshot 引用一起清 |
| 已删除 | `/mnt/pami23/zhuyin/dataset/1` | 约 24.99 GB | 旧 AudioSet；用户确认无需保留，递归删除完成 |
| 已删除 | `${DYNAMIC_HOME}/train/*` | 约 674.0 GB（du，实际释放按 df 核验） | 用户确认全部清理；保留空的 `train/` 根目录 |

原始 A2B 约 1.3 TB 不列为近期清理对象：重新下载成本高，且规范 FOA 适配器尚未完成。完成原始文件
manifest、阵列几何 hash、FOA 派生可重建验证和至少一份异地/上游可用性确认后，才能讨论只保留派生集。

## Legacy Published

These stores remain readable for rollback or reproduction. They are not current
consumer defaults, and every loader call must name its lineage explicitly.

| Asset | Path | Status | Consumer contract |
|---|---|---|---|
| WMT19 Qwen cycle-v1 translation speech | `${STATIC_HOME}/datasets/wmt19/machine_translation/qwen3-0.6b/branches/{direction}/text_to_speech/qwen/cycle-v1/waveform/train` | published legacy growing prefixes for `zh-en` and `en-zh`; canonical leaves link to old physical stores | explicit `synthesize("qwen", qwen_lineage="cycle_v1")` |
| WMT19 Qwen cycle-v1 BiCodec `zh-en` | `${STATIC_HOME}/datasets/wmt19/machine_translation/qwen3-0.6b/branches/zh-en/text_to_speech/qwen/cycle-v1/tokenizer/bicodec/train` | 3,521 committed aligned pairs | explicit `synthesize("qwen", qwen_lineage="cycle_v1").tokenize("bicodec").load()` |
| WMT19 Qwen cycle-v1 GLM4 `zh-en` | `${STATIC_HOME}/datasets/wmt19/machine_translation/qwen3-0.6b/branches/zh-en/text_to_speech/qwen/cycle-v1/tokenizer/glm4/train` | 3,521 committed aligned pairs | explicit `synthesize("qwen", qwen_lineage="cycle_v1").tokenize("glm4").load()` |

## Staging

| Asset | Path | Status | Promotion gate |
|---|---|---|---|
| Dynamic WMT19 producer outputs | `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/` | isolated benchmark stores and reports | never adopt by path alone; advance the source-owned `produce()` contract |
| WMT19 Qwen random-v2 translation speech | `${STATIC_HOME}/datasets/wmt19/machine_translation/qwen3-0.6b/branches/{direction}/text_to_speech/qwen/random-v2/waveform/train` | legacy growing waveform plus `zh-en` BiCodec/GLM4 tokenizer jobs | select only with `qwen_lineage="random_v2"` |

## Scratch And Cache

| Asset | Path | Status | Rule |
|---|---|---|---|
| Qwen-TTS resume dirs | hidden `.resume` paths under Qwen dataset roots | job-local state | monitor/debug only; never expose through loader contracts |
| UniST pinned Hugging Face source | `${STATIC_HOME}/anydataset/cache/sources/6c49530917473632` | revision `9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f`; 19,785,924 train rows; 71 GB source cache plus 29 GB shared Hub blobs; first/last canonical reads passed on 121 | consume through `zhuyin.datasets.unist.UniST`; cache paths are AnyDataset internals and must not enter callers |

## Missing Or Pending

| Asset | Expected path | Why it matters | Next action |
|---|---|---|---|
| WMT19 MOSS waveform view | `$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>` | source-owned speech view | produce with `WMT19(...).synthesize("moss").produce(...)` |
| WMT19 LongCat token view | `$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>` | aligned source-owned token view | produce after waveform with `.tokenize("longcat").produce(...)` |
| Qwen-TTS speaker grid v2 family | `$STATIC_HOME/datasets/wmt19/qwen_tts/speaker_grid/{waveform,tokenizer/<name>}/train_0_10000_v2_<digest>` | new production identity binds source filter, roles, speakers, provider and output | produce waveform first, then tokenizer/BPE siblings with the shared `--variant`; verify each manifest before changing loader defaults |
| Qwen-TTS GLM4 tokenizer grid v2 | `$STATIC_HOME/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/glm4/train_0_10000_v2_<digest>` | new tokenizer resource over the matching v2 waveform | produce with `jobs/wmt19/qwen_tts/speaker_grid/glm4.sh`, then verify the manifest |
| WMT19 native Qwen validation speech | `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation` | 3,981 paired source/target validation samples without generated translation; production is active through the old physical store | run `jobs/wmt19/qwen_tts/source_validation_speech.sh`, then verify sealed fixed read |
| CVSS-T evaluation view | `${DYNAMIC_HOME}/datasets/cvss-t/v1.0` (staging) | 4,897 pairs correspond to CoVoST 2 Chinese `test`, not the current 4,843-row `validation`; CoVoST 2 test loader materializes 4,898 rows, and filename intersection with CVSS-T removes `common_voice_zh-CN_18747192`; CVSS-T adds voice-transferred English target speech and normalized target text; target WAV is 24 kHz mono PCM, about 6.292 h | archive `cvss_t_zh_en_v1.0.tar.gz` (3,103,162,925 bytes; MD5 `6c568e502f5a83d56a0e206e005f34bd`); target `test/` has 4,897 WAV and `test.tsv` has 4,897 rows; manifest SHA256 `00ac07175a53462033abe2a65bb619a7cac8ccbf044471b9560d9e98eaaff81b`; publish bidirectional waveform and LongCat views after explicit resampling/codec gate |

## Promotion Rules

- Published assets live under the canonical logical root and match their declared loader contract;
  staging roots are never searched as compatibility fallbacks.
- The unversioned-looking `train_0_10000` speaker-grid rows above are historical v1
  published stores and remain the loader defaults. New production jobs derive a
  `train_0_10000_v2_<digest>` variant and must not overwrite or relabel those v1 stores.
- Historical `${STATIC_HOME}/datasets/wmt19_tts/{base,longcat,...}` data may remain on disk,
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
