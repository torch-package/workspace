# WMT19 speech views

WMT19 的 speech 资源只通过 source-owned 动态链访问：

```python
from zhuyin.datasets.wmt19 import WMT19

speech = WMT19(split="train").synthesize("moss")
tokens = speech.tokenize("longcat")
```

历史 `$STATIC_HOME/datasets/wmt19_tts/{base,longcat,...}` prepared-store loader、
selection artifact、prepare/codec/filter/BPE workflow 以及对应 jobs 已删除。应用代码和维护脚本都
不能回退到该布局，也不能重新提供独立 `moss_tts.waveform()` / `moss_tts.codec()` 入口。

当前 canonical 布局由逻辑链直接决定：

```text
$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>
$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>
```

`load()` 只读打开当前 epoch 固定的 committed prefix；`speech.produce(...)` 和
`tokens.produce(...)` 是唯一会加载模型、写入 staging 并推进 committed coverage 的显式 producer。
filter 只影响最终 selection，不改变合成、tokenization、provider identity 或物理 store。
当前接口与生命周期见 [`wmt19.md`](wmt19.md)；旧在线原型的历史性能结果保留在
[`004-wmt19-dynamic-view-performance.md`](../experiments/results/004-wmt19-dynamic-view-performance.md)。
