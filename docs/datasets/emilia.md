# Emilia

`zhuyin.datasets.emilia` 提供官方 Emilia 多语言语音数据入口，并复用 AnyDataset 的 Emilia
preset 处理 WebDataset shard 选择与 canonical sample 映射：

```python
from anydataset import Lang
from zhuyin.datasets.emilia import Emilia

all_train = Emilia().load()
german = Emilia(language=Lang.DE, subset="emilia").load()
pinned = Emilia(language="zh", revision="<hub-commit>").load()
```

## 默认契约

- 默认 split：`train`
- 默认 language：`None`，读取上游支持的全部语言
- 支持语言：`de`、`en`、`fr`、`ja`、`ko`、`zh`
- 默认 subset：`all`，同时包含 `Emilia` 和 `Emilia-YODAS`
- 可选 subset：`emilia`、`emilia-yodas`（`yodas` 也会规范化为后者）
- 默认 revision：`None`，跟随 Hub 当前版本；需要可复现快照时显式传 commit

每条样本是标准 `anydataset.Sample`：

```text
(Role.DEFAULT, Modality.AUDIO) -> AudioView.WAVEFORM, AudioMeta.DURATION/SPEAKER_ID
(Role.DEFAULT, Modality.TEXT)  -> TextView.TEXT, TextMeta.LANG
```

`Emilia` 是 frozen resource，只暴露逻辑 split、单语言 shard 选择、edition subset 和 revision。
官方 repository、`data_files` pattern、cache 目录和 streaming policy 均由 loader 与 AnyDataset preset
私有维护；公开入口不接受 repository、`**load_options` 或专用 root。

## 自动加载

`Emilia(...).load()` 只构造惰性 map-style `AnyDataset`。首次执行 `len(dataset)`、索引或迭代时，
`Source.HF` 从官方 `amphion/Emilia-Dataset` 准备所选 WebDataset shards，并写入
`$ANYDATASET_HOME/cache/sources/<spec-id>`；后续访问复用同一 source cache。

官方 repository 受 Hugging Face 访问控制且数据量很大。首次访问前应先在 Hugging Face 接受数据集
条款、让运行环境能够读取相应 token，并按任务显式选择 `language` / `subset` 以控制下载范围。
入口不会自动启用 streaming，也不会在访问失败时切换镜像或其他本地布局。
