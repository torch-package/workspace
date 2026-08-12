# LibriTTS

`zhuyin.datasets.libritts` 提供 canonical TTS 验证入口，与 CoVoST 2 的 S2TT 验证和主训练
S2ST 数据分开：

```python
from zhuyin.datasets.libritts import LibriTTS

validation = LibriTTS().load()
test = LibriTTS(split="test-clean").load()
```

## 默认契约

- 默认逻辑 split：`dev-clean`
- 默认 revision：`35f26bdafa9883b5524f17931216af78632db8eb`
- 默认大小：5,736 条
- 音频采样率：24 kHz
- 文本字段：`text_normalized`

每条样本是标准 `anydataset.Sample`：

```text
(Role.DEFAULT, Modality.AUDIO) -> AudioView.WAVEFORM, AudioMeta.DURATION/SPEAKER_ID
(Role.DEFAULT, Modality.TEXT)  -> TextView.TEXT=text_normalized, TextMeta.LANG=Lang.EN
```

原始未规范化文本、chapter id、物理文件名和镜像内部 row id 不属于首版稳定返回契约。

`LibriTTS` 是 frozen resource，只持有官方逻辑 split 和 revision。官方 split 到 mirror
split/config 的映射以及 canonical TTS row mapping 都由 AnyDataset preset 负责。waveform 解码时，
row mapping 根据真实 time dimension 和 sample rate 自动写入有限正数 `AudioMeta.DURATION`。

入口接受 LibriTTS 官方 split 名：`dev-clean`、`dev-other`、`test-clean`、`test-other`、
`train-clean-100`、`train-clean-360`、`train-other-500`。它们在内部映射到 Hub 使用的点号 split，
并自动选择只包含所需数据的最小 config；调用方不需要也不能传 `config_name`。

## 自动加载

`LibriTTS(...).load()` 本身不下载。首次执行 `len(dataset)`、索引或迭代时，anydataset 的 `Source.HF`
通过 `load_dataset()` 下载 pinned `mythicinfinity/libritts` Parquet 分发并写入
`$ANYDATASET_HOME/cache/sources/<spec-id>`。默认 `dev-clean` 约 1.54 GB，首次验证前应确认 cache
位置容量足够；后续访问复用缓存。

workspace 使用当前 Hub repo id，而不是 card 示例中的旧名 `blabble-io/libritts`。repo、
`data_files`、`cache_dir` 和 streaming 都保持私有；公开入口不接受 `**load_options`，防止同一逻辑
资源出现不同物理语义。
LibriTTS 原始数据按 CC BY 4.0 发布，使用和发布结果时需要保留 attribution。
