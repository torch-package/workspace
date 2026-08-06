# Common Voice

`zhuyin.datasets.common_voice` 通过不可变的 `CommonVoice` 对象暴露物理 source、过滤选择和
在线物化 tokenizer view。它不管理 run 目录、speaker vocabulary 或具体实验的逻辑数据集命名。

## Default

- 默认 split：`train`
- 默认 source 根目录：`$STATIC_HOME/datasets/common_voice`

source 根目录按这个顺序解析：

1. `CommonVoice(root=...)`
2. `zhuyin.env.static_home() / "datasets/common_voice"`

`static_home()` 优先读取 `$STATIC_HOME`；未设置时使用 `LOCATION` 对应默认值并发
`RuntimeWarning`。路径解析是纯函数调用，不修改进程环境。显式传 `root` 时不解析
workspace 默认路径，也不产生默认路径 warning。

如果 `root` 指向 `cv-corpus-*` 下面的具体语种目录，语种由目录名推断；否则交给
anydataset 的 Common Voice preset 从根目录结构推断最新语料版本和默认语种。

## Source API

```python
from anydataset import AudioMeta, Modality, Role
from zhuyin.datasets.common_voice import CommonVoice

dataset = CommonVoice(split="train").load()
sample = next(iter(dataset))
audio = sample[(Role.DEFAULT, Modality.AUDIO)]
speaker = audio.meta[AudioMeta.SPEAKER_ID]
```

临时读取其他物理目录时直接把 source root 绑定到资源对象：

```python
dataset = CommonVoice(root="/data/common_voice", split="dev").load()
```

Common Voice 的 `client_id` 已由 anydataset preset 收进 default audio 的
`AudioMeta.SPEAKER_ID`。如果后续实验需要 speaker vocabulary，应由具体实验从数据集样本
统计生成，而不是作为 Common Voice loader 的独立入口。

加载入口不写入 workspace 或第三方环境变量。第三方变量由对应脚本或调用环境显式设置。

## Filter and tokenizer views

每一层 `filter()` 都只决定最终返回哪些样本；过滤器会在线扫描该阶段的完整 universe，
`tokenize()` 也始终覆盖完整的输入 universe。因此一对一转换前后的 `sample_id` 和 index
对齐不会被过滤打断。

```python
from zhuyin.datasets.common_voice import CommonVoice

tokens = (
    CommonVoice(root="/data/common_voice", split="train")
    .filter(audio_rule)
    .tokenize("longcat")
    .filter(token_rule)
)

with tokens.load(device="cuda:0") as dataset:
    sample = dataset[0]
```

`CommonVoice(...).tokenize("longcat")` 使用 AnyTrain 的 native LongCat contract：
`AudioView.LONGCAT` 的值是包含 `semantic` 和 `acoustic` 的 mapping。末端 token filter 扫描完整
token universe，但不会改变 token store 的 identity、coverage、`status()` 或 `finalize()`；
ordered selection intersection 只在返回样本时应用。

`load()` 对整个 tokenizer view 只做一次二选一：

1. compatible canonical store 已完整发布时，只打开这个 store；
2. canonical store 不存在时，从完整 Common Voice source universe 在线生成被访问的 token，
   并把结果异步写入 private staging fragments。

不存在逐 sample 或逐 batch 的物理/在线混合命中。partial staging 不作为数据集读取；在线路径
每次访问都执行 tokenizer provider，staging sink 只对磁盘持久化去重。生成结果在 provider
完成后立即返回，只有磁盘写入异步。

在线数据集持有 writer lock，必须用 context manager 或显式 `close()`；当前限定单进程和
`DataLoader(num_workers=0)`。默认 `load()` 使用 CPU，训练时应显式传入实际 device。

online 和 canonical 两条路径返回相同 schema：

- default audio：`AudioView.LONGCAT`，以及 `AudioMeta.SPEAKER_ID` 和
  `AudioMeta.LABELS`；
- default text：`TextView.TEXT` 和 `TextMeta.LANG`；
- source 的 `FILE` / `WAVEFORM` 不进入 tokenized view。

## Identity and paths

默认物理位置分离：

```text
canonical: $STATIC_HOME/datasets/common_voice_tokenized/<tokenizer>/<split>
staging:   $DYNAMIC_HOME/anydataset/materialize/common_voice_tokenized/<tokenizer>/<split>
```

`CommonVoice(root=...)` 的 `root` 只选择 raw source；`.tokenize("longcat", root=...)` 的
`root` 指向一个精确的 canonical token store。自定义 canonical root 会在上述 dynamic staging
根下使用由 canonical 路径派生的隔离子槽，避免多个显式 store 共享活动 fragments；路径哈希
只参与物理隔离，不进入 source、provider 或 transform identity。逻辑 split 是稳定
`dataset_id`，因此 canonical root 的 basename 不会改变 universe identity。

Common Voice `input_id` 由 source schema revision、corpus version、split 和有序 language
selection 计算，不含绝对路径；同一份 corpus 移动到另一个目录仍得到相同 identity。ready
路径会构造一次轻量 source spec 来计算并校验 identity，但不会读取 sample，也不会加载
LongCat。因而 source metadata/spec 必须仍可解析。

tokenizer `provider_id` 是全局 AnyTrain backend 与 AnyDataset adapter provenance，不写入 sample，
也不包含 dataset、filter、sample、device、cache 或物理路径。当前 `longcat` 固定到：

```text
artifact: meituan-longcat/LongCat-Audio-Codec
revision: 5c2493c6c68959bd9ad4b06cc3df9292fc1d670f
schema:   semantic_acoustic
```

provider factory 只有在 online/finalize 真正需要生成时才 lazy import AnyTrain、核验 registry
identity 和静态 audio spec，再加载模型。ready store 和 `status` 路径都不加载 tokenizer。

## Status and publication

普通训练访问不保证 sampler 覆盖全部 source index，因此不会自动发布 canonical store。使用统一
tokenizer workflow 查询覆盖度或补齐并发布：

```bash
python -m scripts.common_voice.tokenizer_view status longcat
python -m scripts.common_voice.tokenizer_view finalize longcat --devices auto
```

`status` 是只读操作。`finalize` 对完整 source universe 工作，复用 compatible staging，并只对
缺失 index 调 provider；只有 coverage 精确等于 `range(len(source))`，且
identity/schema/provenance 全部一致时才原子发布 ready store。active online writer、损坏或
不兼容的 canonical/staging state 都直接报错，不会静默 fallback。

location-neutral job wrapper：

```bash
jobs/common_voice/tokenizer/longcat.sh --devices auto
```

wrapper 只 source `jobs/env.sh` 并调用上述真实 Python 入口；GPU 可见性由调度器或提交命令
负责。
