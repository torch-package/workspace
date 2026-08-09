# Synthetic S2ST

`zhuyin.datasets.s2st` 提供持续增长的多源 speech-to-speech 数据集。一个 resource 固定
translator、TTS、voice mode 和 source 声明，并暴露 source、translation 和 speech 三个
逻辑视图以及两个生成后质量门：

```python
from zhuyin.datasets.s2st import FactorySpec, source

resource = source(
    languages={
        "zh": [{"name": "wmt19-zh", "dataset": "wmt19.zh"}],
        "en": [{"name": "wmt19-en", "dataset": "wmt19.en"}],
    },
    translator="qwen3-0.6b",
    tts="qwen3-customvoice",
    speaker_list=["vivian", "ryan"],
    initial_sources=8,
    interval_sources=256,
)

source_data = resource.source.load()
translated = resource.translation.load()
speech = resource.speech.load()

translation_candidates = resource.translation.candidates()
translation_decisions = resource.translation.quality.decisions()
speech_candidates = resource.speech.candidates()
speech_decisions = resource.speech.quality.decisions()
```

`resource.source`、`resource.translation` 和 `resource.speech` 都提供 `load()`、
`status()`、`produce()` 和 `factory()`。translation 和 speech 还提供 `candidates()` 与
`quality`；前者读取完整一对一 materialization，后者暴露 decision `load/status/produce/factory`
和底层 `DecisionView`。resource 本身不提供带 stage 参数的加载入口。

## Views and committed prefixes

完整链路按下面的依赖顺序推进，但可以分别放到不同设备或进程执行：

```text
source -> translation -> translation_filter -> speech -> speech_filter
```

- `source` 从已完成 decision 的声明 source 中冻结输入文本和 family 元数据。
- `translation` 为每个 committed source sample 增加 target text；`translation_filter` 使用
  canonical source/target language metadata 选择对应 `TranslationQualityProfile`。
- `speech` 为每个 committed translation sample 增加 source/target waveform；`speech_filter`
  使用固定 Whisper large-v3 与 UTMOS22 规则记录 ASR、MOS、时长、振幅和 flags。

两个 transform 始终覆盖完整 candidate universe；filter selection 不裁剪物理 transform，也不改变
provider identity。`translation.load()` 返回 translation `accept`，`speech.load()` 返回
translation 与 speech 两道 `accept` 的稳定 `pair_id` 交集。`review` / `reject` 及 reason/metrics
仍保留在同一 decision generation 中供审计，不会因为训练只选 `accept` 而消失。

每次 `load()` 只读打开调用时可见的 fixed committed prefix。已打开的数据集长度和 index
集合保持不变；调用方在 epoch 或显式工作流边界重新 `load()` 才能看到后续 commit。没有可见
sample 时返回合法的空前缀，不加载模型、不启动 writer，也不等待后台刷新。

`status()` 返回 AnyDataset `MaterializationStatus`，其中 `completed_samples` 是当前可读数量。
translation 的 `expected_samples` 来自 source 覆盖，speech 的 `expected_samples` 来自
translation 覆盖；source 没有固定上游总量时可以返回 `None`。`sealed` 只表达显式封闭状态，
空闲不等于完成。

物理 commit 分段、恢复状态和 lineage 校验都是实现细节。调用方从索引 0 读取完整 committed
prefix，不选择物理分段，也不需要 compact 或手动归并。损坏、不兼容或交叉 lineage 的状态
直接报错，不 fallback 到 toy 或其他路径。

## Production

每个 generation 或 quality `produce()` 只执行一次有界 producer invocation；持续补产由 scheduler 显式重复
调用，不存在 live loop：

```python
resource.source.produce(
    FactorySpec(options={"batch_size": 1024}, num_workers=2)
)
resource.translation.produce(
    FactorySpec(devices=("0",), options={"batch_size": 256}, num_workers=0)
)
resource.translation.quality.produce(
    FactorySpec(options={"batch_size": 1024, "device": "cpu"})
)
resource.speech.produce(
    FactorySpec(
        devices=("1", "2", "3"),
        options={"batch_size": 128, "max_new_tokens": 96},
        num_workers=2,
    )
)
resource.speech.quality.produce(
    FactorySpec(devices=("4",), options={"batch_size": 1})
)
```

`factory(spec)` 返回同一次调用的 location-neutral command 和 environment，供外部 scheduler
提交。等价的完整 descriptor 可通过 `resource.generate(...)` 获得；公开 factory 名按依赖顺序固定为
`source`、`translation`、`translation_filter`、`speech` 和 `speech_filter`。

五个 factory 的 devices、options、`num_workers` 和 profile 文件互相独立。source 和
translation_filter 可以只用 CPU；translation、speech 和 speech_filter 使用各自显式声明的
visible devices。`num_workers` 只控制当前 factory 读取已经物理成型数据的 DataLoader，不跨
factory 共享。

translation 支持 `batch_size`；speech 支持 `batch_size`、`max_new_tokens`、`temperature`、
`top_p`、`seed` 和 backend `extra`。三个 filter factory 接受 AnyDataset decision execution
options；source 还可用 `commit_samples` 限制一次 source 增量。无效或不支持的选项在模型加载前失败。

每个 invocation 写入 `<root>/profiles/<factory>.jsonl`。记录包含物理设备、
进程内设备、options、`num_workers`、模型加载时间、stage 时间、吞吐、sample 数、每个 worker
的峰值显存和失败类型。性能分析必须分别报告每个 factory，并针对每种被测设备给出最佳吞吐
参数及适用条件；设备比例以 source、translation、speech 的实测稳态吞吐接近为目标。

## Sources and growth

同一物理数据集可以声明多次，但每个 source slot 必须有稳定且唯一的 `name`；每个名字拥有
独立 cursor。默认 resource 使用同一份 filtered WMT19 zh-en 数据建立中文 source slot 和英文
source slot。原 WMT19 对侧文本不会直接成为生成 target。

增长量以 source family 表达：

```yaml
initial_sources: 8
interval_sources: 256
```

新增语言先 backfill 已有 family，再补齐该语言自己的 source，最后恢复普通 round-robin 增长。
语言、source slot 和 speaker 只能 append，不能删除、重命名或重排。已有 family 的 speaker 和
source waveform 会保持冻结；扩展 speaker pool 只影响后续 family。

WMT19 只是可选 source binding。默认 WMT19 binding 会先显式推进 filter decision coverage，
再让 source factory 读取 committed selection；translation 不会隐式生成 source，speech 也不会
隐式生成 translation。

需要用 model_v2 作为在线 source gate 时，在两个 WMT19 slot 上声明同一个 filter policy：

```python
resource = source(
    languages={
        "zh": [{"name": "wmt19-zh", "dataset": "wmt19.zh", "options": {"filter": "model_v2"}}],
        "en": [{"name": "wmt19-en", "dataset": "wmt19.en", "options": {"filter": "model_v2"}}],
    }
)
resource.source.produce(
    FactorySpec(devices=("0",), options={"batch_size": 512}, num_workers=0)
)
```

两个 slot 的 decision identity 相同，因此 source invocation 只推进一次 model_v2 window，再由
中文和英文 cursor 复用同一个 committed `accept` prefix。source job 必须通过
`S2ST_SOURCE_PYTHON` 选择安装了 `wmt19-model-v2` 可选依赖的 workspace runtime；`devices`
只声明调度可见设备，AnyDataset 的 `device=auto` 在该可见集合内执行 filter。默认 binding 仍使用
轻量 filter，避免普通 CPU source job 隐式加载 TensorFlow/Bicleaner。

## Voice modes

同一个 TTS profile 为每个 family 合成 source 和 target audio：

- `qwen3-customvoice` 使用 `speaker_list`。producer 启动时在每个 replica 上检查完整 speaker
  capability；不支持的 speaker 会在生成前报错。
- `moss-tts-v1.5` 使用 source `reference_audio`。每个 source slot 必须提供 waveform；内置
  CoVoST 2 binding 支持，WMT19 不支持。

codec 不属于 S2ST 生成阶段。`speech` 返回 waveform，消费侧需要 token view 时再通过对应
materializer 派生。

## Identity and toy data

provider identity 包含固定模型 revision、runtime、dtype 和会改变输出的推理选项；device、
worker 数、cache 路径和本地 placement 不进入 identity。不同设备 replica 必须报告同一个
provider identity。

`resource.toy().load()` 返回与真实 S2ST pair schema 对齐的确定性 waveform 数据，只用于有界
性能 probe。它从不作为缺失或损坏生产数据的隐式 fallback。
