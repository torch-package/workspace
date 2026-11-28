# CoVoST 2

`zhuyin.datasets.covost2` 提供 canonical S2TT 验证入口。默认读取中文语音、中文转写和英文
翻译，不把它当成 S2ST 验证集：

```python
from zhuyin.datasets.covost2 import CoVoST2

validation = CoVoST2().load()
reverse = CoVoST2(source_lang="en", target_lang="zh-CN").load()
```

## 默认契约

- 默认 split：`validation`
- 默认方向：`zh-CN -> en`
- 默认 revision：`17c8c81e331e7a6929118121771a58c7ef7331d8`
- 默认 validation 大小：4,843 条
- 音频采样率：16 kHz

每条样本是标准 `anydataset.Sample`：

```text
(Role.SOURCE, Modality.AUDIO) -> AudioView.WAVEFORM, AudioMeta.DURATION/SPEAKER_ID
(Role.SOURCE, Modality.TEXT)  -> TextView.TEXT=sentence, TextMeta.LANG=source
(Role.TARGET, Modality.TEXT)  -> TextView.TEXT=translation, TextMeta.LANG=target
```

`CoVoST2` 是 frozen resource，只持有 split、source/target language、revision 和可选的
`hotwords_table`。方向、split、
Hub config alias 与 raw row 到 canonical S2TT sample 的映射由 AnyDataset `CoVoST2` preset 负责。
它只支持 CoVoST 2 正式发布的翻译方向，不把语种做笛卡尔积。`zh`、`zh-CN`、`zh_CN` 统一选择
`zh-CN` 数据；`sv` 同理选择 `sv-SE`。CoVoST 2 还包含 `cy`、`lv`、`mn`、`ta` 方向，但当前
`anydataset.Lang` 无法表达这些语言，因此入口会明确失败，不会省略语言 metadata 或静默改成
`Lang.UND`。

waveform 解码时，AnyDataset row mapping 根据真实 time dimension 和 sample rate 写入有限正数
`AudioMeta.DURATION`；workspace 不再重复计算。

## 自动加载

`CoVoST2(...).load()` 只构造 `AnyDataset`，不在调用时下载。首次执行 `len(dataset)`、索引或迭代时，
`Source.HF` 调用 Hugging Face `load_dataset()` 自动下载并解码内嵌音频；数据进入
`$ANYDATASET_HOME/cache/sources/<spec-id>`，后续访问复用同一 source cache。Hub endpoint、token
和 download policy 仍由运行环境控制。

官方 `facebook/covost2` 是 dataset script，并要求调用方先手工准备 Common Voice 4；新版本
`datasets` 也不再加载该脚本。为了满足自动加载，workspace 私下使用
`fixie-ai/covost2` 的 Parquet+audio 分发镜像并固定 revision。调用方不能覆盖 repo、
`config_name`、`data_files`、`cache_dir` 或 `streaming`，也不能通过 `**load_options` 绕过这个稳定契约。

该镜像的 dataset card 未单独声明 license；原 CoVoST 2 发布声明为 CC BY-NC 4.0。使用和发布
评测结果时应保留原数据集 attribution，并按非商业许可核对用途。

## 热词表（读时挂载）

`hotwords_table` 指向一份 JSONL 表，每行按 token store 的 `sample_id` 锚定一条样本：

```json
{"sample_id": "spec:<dataset-id>:<row>", "gloss": [{"source_term": "Tesla", "target_term": "特斯拉汽车"}], "pool": [{"source_term": "Padua", "target_term": "帕多瓦"}]}
```

`tokenize_with_hotwords(tokenizer, root=...)` 先读表，再在 `tokenize()` 的 view 之上返回
`_HotwordView`。它本身就是 map-style 数据集：`output_dir` / `input_id` 委托给 token view，
首次访问时才打开 token store。读到表里有的行时，`gloss` 挂到 SOURCE transcript 的
`TextMeta.HOTWORDS`，`pool` 挂到 `TextMeta.HOTWORD_POOL`；`gloss` / `pool` 缺省或为空即视为
没有，表里没有的行原样返回。底层 token store 与它的 schema 不被改写，所以这是独立于底座
数据集声明的派生标注视图，不产出新的 store。

```python
from anydataset.types import Modality, Role
from zhuyin.datasets.covost2 import CoVoST2

store = CoVoST2(
    split="train", source_lang="en", target_lang="zh-CN", hotwords_table="hotwords_table_train.jsonl"
).tokenize_with_hotwords("longcat")
hotwords = store[0][(Role.SOURCE, Modality.TEXT)].hotwords()
```

读表时明确报错的情况：重复的 `sample_id`、非 JSON 行、缺少 `source_term` / `target_term` 的
词条。token store 必须提供 `sample_id()`，否则首次访问时失败。
