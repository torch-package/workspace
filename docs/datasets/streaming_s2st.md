# Streaming S2ST（已弃用）

`zhuyin.datasets.wmt19.streaming_s2st` 只保留给旧的 WMT19 immutable-store
实验和历史结果复现。它不再是新训练、数据生成或设备配置的入口，也不会继续扩展新的模型、语言、
speaker 或 snapshot 增长能力。

新代码统一使用 [`zhuyin.datasets.s2st`](s2st.md)：

```python
from zhuyin.datasets.s2st import source

resource = source(
    languages={
        "zh": [{"name": "zh-source", "dataset": "wmt19.zh"}],
        "en": [{"name": "en-source", "dataset": "wmt19.en"}],
    },
    translator="qwen3-0.6b",
    tts="qwen3-customvoice",
    speaker_list=["Vivian", "Ryan"],
    initial_sources=8,
    interval_sources=256,
)

access = resource.access()
generation = resource.generate()
toy = resource.toy()
```

新入口的 lineage 绑定模型和 voice 语义，语言、source slot 与 speaker 通过只追加的 declaration
revision 扩充；WMT19 只是一种可替换的 source binding。生成侧只暴露 `translation` 和 `tts` 两个
工厂；最终 catalog 发布 waveform，codec 由消费 runtime 在线执行。设备列表、单卡 toy 路由和未列
设备用于训练的规则属于消费工程，不写入 workspace source。

旧 `jobs/streaming_s2st/` 与 `scripts/streaming_s2st/` 同样只用于历史复现；新的持续生成入口是
`jobs/s2st/producer.sh` 和 `scripts.s2st.producer`。
