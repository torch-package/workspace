# WMT19 source-owned speech views

本文只描述从原生 `WMT19` 直接派生的 source-owned speech 视图，不描述当前
translation-to-speech 生产主线。当前主线是 generated translation model-v2 `accept` 派生的
Qwen `cycle_v3`，见 [`wmt19.md`](wmt19.md) 和
[`wmt19/qwen_tts.md`](wmt19/qwen_tts.md)。

WMT19 的 speech 资源只通过 source-owned 动态链访问：

```python
from zhuyin.datasets.wmt19 import WMT19

speech = WMT19(split="train").synthesize()  # CosyVoice 3
tokens = speech.tokenize("longcat")
```

历史 `$STATIC_HOME/datasets/wmt19_tts/{base,longcat,...}` prepared-store loader、
selection artifact、prepare/codec/filter/BPE workflow 以及对应 jobs 已删除。应用代码和维护脚本都
不能回退到该布局，也不能重新提供独立 `moss_tts.waveform()` / `moss_tts.codec()` 入口。

当前 canonical 布局由逻辑链直接决定：

```text
$STATIC_HOME/datasets/wmt19/speech/cosyvoice3/waveform/<split>
$STATIC_HOME/datasets/wmt19/speech/cosyvoice3/longcat/<split>

# Explicit legacy MOSS provider only.
$STATIC_HOME/datasets/wmt19/moss_tts/waveform/<split>
$STATIC_HOME/datasets/wmt19/moss_tts/longcat/<split>
```

CosyVoice source synthesis requires `prompt_audio=...` or
`COSYVOICE_PROMPT_AUDIO`; custom prompt content must also use a stable
`prompt_id`. Explicit `.synthesize("cosyvoice2")` shares the same lifecycle,
while `.synthesize("moss")` retains the existing MOSS store identity.

CosyVoice 的上游公开推理入口仍是单条文本。设置 `load_vllm=True, max_concurrency=N`
后，AnyTrain 并发提交最多 `N` 条请求，让上游 vLLM queue 对 LLM 阶段做
dynamic batching；Flow/HiFT 仍逐条解码。未显式传 `batch_size` 时，`speech.produce()` 会使用
`max_concurrency`，显式值仍优先。`max_concurrency` 只影响执行吞吐，不进入 provider/store
identity；大于 1 时必须同时启用 vLLM。RTX 4090 D 的两版生产起点都是
`max_concurrency=4`；并发 8 已确认回退，设备或 runtime 改变后应重测。结果见
[`014-wmt19-cosyvoice-vllm-concurrency.md`](../experiments/results/014-wmt19-cosyvoice-vllm-concurrency.md)。

`load()` 只读打开当前 epoch 固定的 committed prefix；`speech.produce(...)` 和
`tokens.produce(...)` 是唯一会加载模型、写入 staging 并推进 committed coverage 的显式 producer。
filter 只影响最终 selection，不改变合成、tokenization、provider identity 或物理 store。
当前接口与生命周期见 [`wmt19.md`](wmt19.md)；旧在线原型的历史性能结果保留在
[`004-wmt19-dynamic-view-performance.md`](../experiments/results/004-wmt19-dynamic-view-performance.md)。
