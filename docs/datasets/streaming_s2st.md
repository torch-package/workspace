# Streaming S2ST

`zhuyin.datasets.wmt19.streaming_s2st` 是 WMT19 双向 seed 合成结果的独立资源入口。它与
`moss_tts` 使用相同的标准 `base/` 加 codec sibling 物理布局，但不属于原始 WMT19 TTS
资源，也不读取 `speech_translation_v1` 等旧 selection。

```python
from zhuyin.datasets.wmt19 import streaming_s2st

waveforms = streaming_s2st.waveform(root="/path/to/snapshot").load()
codes = streaming_s2st.codec("longcat", root="/path/to/snapshot").load()
```

未传 `root` 时，入口默认读取 `datasets_home() / "streaming_s2st"`。显式 root 和默认 root
都遵循：

```text
<root>/
  base/       # teacher 生成的 source/target text + waveform
  longcat/    # 与 base 一一对应的 codec view
  ...         # 其他 codec sibling
```

样本数契约固定为：

```text
filtered WMT19 pair: N
translation_seed:    2N
base waveform store: 2N
codec store:         2N
training loader:     2N
```

`translation_seed` 是唯一允许展开方向的层。`streaming_s2st.waveform()`、
`streaming_s2st.codec()` 和 codec materializer 都不得再次交换 source/target 或复制样本。

LongCat 离线 codec view 使用：

```bash
python -m scripts.streaming_s2st.codec_view \
  --root /path/to/snapshot \
  --devices cuda:0
```

该入口从 `base` 读取 source/target waveform，保留两侧文本，以一一映射写入 `longcat`，并在
完成后校验输入、输出 sample count 相等。`--input-id` 和 `--provider-id` 可显式绑定生产输入及
codec 版本；省略 `input-id` 时从 ready base manifest 派生。

本资源只负责已发布 store/snapshot 的路径和读取契约，不拥有合成服务的 queue、lease、retry、
backpressure，也不拥有训练 checkpoint cursor。生产 DAG 与训练消费状态由具体工程维护。
