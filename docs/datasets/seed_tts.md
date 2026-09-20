# Seed-TTS Eval

`zhuyin.datasets.seed_tts` 提供 pinned Seed-TTS 客观评测入口：

```python
from zhuyin.datasets.seed_tts import SeedTTS

zh = SeedTTS().load()
en = SeedTTS(split="test_en").load()

# LongCat prompt-audio view (SOURCE waveform → AudioView.LONGCAT)
en_longcat = SeedTTS(split="test_en").tokenize("longcat").open()
```

## 默认契约

- 默认逻辑 split：`test_zh`
- 默认 revision：`6472b794fa8475affa9bf19f6561cc752a58d94c`
- 默认大小：2,020 条
- 分发：`yuekai/seed_tts`（gated Hub mirror）
- 官方 split：`test_en`（1,088）、`test_zh`（2,020）、`test_hard`（400）、
  `wenetspeech4tts`（26）

每条样本是标准 `anydataset.Sample`：

```text
(Role.SOURCE, Modality.AUDIO) -> AudioView.WAVEFORM, AudioMeta.DURATION
(Role.SOURCE, Modality.TEXT)  -> TextView.TEXT=prompt_text, TextMeta.LANG
(Role.TARGET, Modality.TEXT)  -> TextView.TEXT=target_text, TextMeta.LANG
```

本分发不提供 ground-truth target audio，公开契约也不伪造该字段。上游 `id` 不属于
首版稳定返回契约。语言元数据由 split 决定：`test_en` 为 `en`，其余为 `zh`。

`SeedTTS` 是 frozen resource，只持有官方逻辑 split 和 revision。split 校验与
canonical row mapping 由 AnyDataset `Preset.SEED_TTS` 负责。

## LongCat / BiCodec / GLM4 tokenized view

`SeedTTS(...).tokenize("<tokenizer>")` 对 **SOURCE prompt waveform** 物化 audio-token
view，并保留 SOURCE/TARGET text。物理根由逻辑资产声明解析：

| 资产 | parent | relative | 说明 |
| --- | --- | --- | --- |
| `seed_tts/tokenized` | `static` | `datasets/seed_tts_tokenized` | 发布目录，`<tokenizer>/<split>` 由资源模块追加 |
| `seed_tts/tokenized/staging` | `dynamic` | `anydataset/materialize/seed_tts_tokenized` | AnyDataset 分片 staging（可丢弃的 scratch 面） |

发布目录落在 permanent home，staging 落在 scratch home：staging 只是可丢弃的物化中间面，
出问题直接重跑，不需要保留。location 有别的布局时在 `src/zhuyin/_locations/<location>.yaml`
里覆盖对应条目即可，不需要改这个模块。显式 `root` 参数优先于 `STATIC_HOME` / `DYNAMIC_HOME`，
再优先于 YAML 默认。

物化入口（wrapper 不固定 location，按目标环境选择运行档位）：

```bash
jobs/seed_tts/tokenizer_view.sh longcat --split test_en --max-new-samples 1088

# 或一次跑齐全部官方 split
jobs/seed_tts/longcat_all_splits_1g.sh
```

MLP：`jobs/seed_tts/submit_longcat_all_splits_1g_a100.sh`（提交时注入 `HF_TOKEN`）；


物化后的 schema：

```text
(Role.SOURCE, Modality.AUDIO) -> AudioView.LONGCAT, AudioMeta.DURATION
(Role.SOURCE, Modality.TEXT)  -> TextView.TEXT, TextMeta.LANG
(Role.TARGET, Modality.TEXT)  -> TextView.TEXT, TextMeta.LANG
```

## 自动加载

`SeedTTS(...).load()` 本身不下载。首次执行 `len(dataset)`、索引或迭代时，anydataset
的 `Source.HF` 通过 `load_dataset()` 下载 pinned Parquet 分发并写入
`$ANYDATASET_HOME/cache/sources/<spec-id>`；写权限和开发机只读挂载的差异由
`jobs/env.sh` 解析的 location 约定负责，不要在入口里写 location 专属路径。仓库是
gated，任务需要有效的 `HF_TOKEN`，首次物化建议通过 job 提交（见
`jobs/seed_tts/load_smoke.sh`）。

公开入口不接受 `**load_options`，防止同一逻辑资源出现不同物理语义。
