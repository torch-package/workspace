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

`CoVoST2` 是 frozen resource，只持有 split、source/target language 和 revision。方向、split、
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
