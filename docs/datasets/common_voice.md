# Common Voice

`zhuyin.datasets.common_voice` 通过不可变的 `CommonVoice` 对象暴露物理 source、过滤选择和
在线物化 tokenizer view。它不管理 run 目录、speaker vocabulary 或具体实验的逻辑数据集命名。

## Default

- 默认 language：`en`
- 默认 split：`train`
- 默认 source 根目录：`$STATIC_HOME/datasets/common_voice`

source 根目录按这个顺序解析：

1. `CommonVoice(root=...)`
2. `zhuyin.env.static_home() / "datasets/common_voice"`

`static_home()` 优先读取 `$STATIC_HOME`；未设置时使用 `LOCATION` 对应默认值并发
`RuntimeWarning`。路径解析是纯函数调用，不修改进程环境。显式传 `root` 时不解析
workspace 默认路径，也不产生默认路径 warning。

`language` 是公开资源 identity 的一部分；每个 `CommonVoice` 对象只选择一个语言。`root`
可以指向 Common Voice 总根、`cv-corpus-*` 目录或与 `language` 一致的具体语言目录。corpus
版本仍由 anydataset 从目录结构解析，但 workspace 不再把多个语言合并成一个处理资源。

## Source API

```python
from anydataset import AudioMeta, Modality, Role
from zhuyin.datasets.common_voice import CommonVoice

dataset = CommonVoice(language="en", split="train").load()
sample = next(iter(dataset))
audio = sample[(Role.DEFAULT, Modality.AUDIO)]
speaker = audio.meta[AudioMeta.SPEAKER_ID]
```

临时读取其他物理目录时直接把 source root 绑定到资源对象：

```python
dataset = CommonVoice(
    root="/data/common_voice",
    language="zh-CN",
    split="dev",
).load()
```

Common Voice 的 `client_id` 已由 anydataset preset 收进 default audio 的
`AudioMeta.SPEAKER_ID`。如果后续实验需要 speaker vocabulary，应由具体实验从数据集样本
统计生成，而不是作为 Common Voice loader 的独立入口。

加载入口不写入 workspace 或第三方环境变量。第三方变量由对应脚本或调用环境显式设置。

## Filter and tokenizer views

每一层 `filter()` 都只决定最终返回哪些样本；显式 decision producer 扫描该阶段的完整 universe，
`tokenize()` 也始终覆盖完整的输入 universe。因此一对一转换前后的 `sample_id` 和 index
对齐不会被过滤打断。连续调用 `filter()` 会按声明顺序追加 committed decision stage，不会覆盖
之前的规则；各 stage 仍独立绑定完整 source universe，最终 reader 才做 ordered intersection。

```python
from zhuyin.datasets.common_voice import CommonVoice

source = CommonVoice(root="/data/common_voice", language="en", split="train")
audio_rule.bind(dataset_factory=source.load).produce(device="cpu")
tokens = source.filter(audio_rule).tokenize("longcat")
tokens.produce(max_new_samples=1024, commit_samples=256)
token_rule.bind(dataset_factory=source.tokenize("longcat").load).produce(device="cpu")
with tokens.filter(token_rule).load() as dataset:
    sample = dataset[0]
```

`CommonVoice(...).tokenize("longcat")` 使用 AnyTrain 的 native LongCat contract：
`AudioView.LONGCAT` 的值是包含 `semantic` 和 `acoustic` 的 mapping。末端 token filter 扫描完整
token universe，但不会改变 token store 的 identity、coverage、`status()` 或 producer identity；
ordered selection intersection 只在返回样本时应用。

workspace 只允许已经验收的 `bicodec`、`glm4` 和 `longcat` binding。静态 structured stream
spec、provider adaptation 和 lazy model factory 来自 AnyDataset；workspace 只固定 artifact、revision、
implementation identity 与发布 allowlist。filter pipeline 和 materialized-view lifecycle 同样由
AnyDataset 提供，资源层只保留 Common Voice 的 path、schema 和 input identity。

`load()` 对整个 tokenizer view 只做只读 committed-prefix open：

1. 旧的 compatible canonical store 作为 sealed 单 store 打开；
2. 增量物化根存在时，打开调用时已经 commit 的 immutable prefix；
3. 尚未初始化时返回空 logical prefix，不构造 tokenizer 或 writer。

不存在逐 sample 或逐 batch 的物理/在线混合命中。partial staging 不作为数据集读取；在线路径
不会执行 tokenizer provider。训练任务在每个 epoch 重新调用 `load()`，即可获得当时的固定
逻辑前缀；已打开的数据集不会在 epoch 内变长。

`status()` 是可选的只读覆盖检查。每次 `produce(max_new_samples=...)` 最多处理指定数量的新样本，
每累计 `commit_samples` 个连续结果便增加新 reader 可见的覆盖；完整生产任务在脚本或调度器中
显式重复调用。filter 同样为输入 committed prefix 产生一一对应的 decision；未完成的 decision
后缀是 unresolved，不会隐式执行 predicate。默认选择 `accept`，其他标签由
`DecisionView.select(...)` 在读取边界选择。

CLI 的 JSON 状态固定包含 `output_dir`、`expected_samples`、`completed_samples`、
`pending_samples` 和 `sealed`；`produce` 直接报告本次 shared materializer 返回的状态，不再额外
重读一次 catalog。

只有独立的 `produce()` 任务持有 producer lock、选择 device、加载 tokenizer 并写入 staging。
consumer 和 producer 只通过相同物理 root 下的 committed state 通信；consumer
可正常使用 DataLoader worker，不承担 writer 生命周期。

增量物化和 sealed store 两条读取路径返回相同 schema：

- default audio：所选 binding 对应的 `AudioView.BICODEC`、`AudioView.GLM4` 或
  `AudioView.LONGCAT`，以及 `AudioMeta.DURATION`、`AudioMeta.SPEAKER_ID` 和
  `AudioMeta.LABELS`；
- default text：`TextView.TEXT` 和 `TextMeta.LANG`；
- source 的 `FILE` / `WAVEFORM` 不进入 tokenized view。

## Identity and paths

默认物理位置分离：

```text
canonical: $STATIC_HOME/datasets/common_voice_tokenized/<tokenizer>/<language>/<split>
staging:   $DYNAMIC_HOME/anydataset/materialize/common_voice_tokenized/<tokenizer>/<language>/<split>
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

provider factory 只有在 `produce` 真正需要生成时才 lazy import AnyTrain、核验 registry
identity 和静态 audio spec，再加载模型。ready store 和 `status` 路径都不加载 tokenizer。

BiCodec/GLM4 的 length-aware batching cost 通过独立 sidecar 生成，再显式传给 producer：

```bash
python -m scripts.common_voice.bicodec_costs \
  --root /data/common_voice --language en \
  --tokenizer bicodec --output /tmp/bicodec-costs.json
python -m scripts.common_voice.tokenizer_view produce bicodec \
  --source-root /data/common_voice --language en \
  --costs-file /tmp/bicodec-costs.json \
  --max-batch-memory 55000
```

sidecar schema 绑定 tokenizer、logical source identity、有序 audio-file row digest、sample count
和 AnyTrain estimator identity；producer 在加载模型前逐项验证。历史裸整数数组不会自动接受，
只能通过 `bicodec_costs --legacy-costs ...` 显式绑定到当前 source 后迁移。

## Status and production

普通训练访问不保证 sampler 覆盖全部 source index，因此不会自动推进物化覆盖。使用统一
tokenizer workflow 查询覆盖度或显式补齐：

```bash
python -m scripts.common_voice.tokenizer_view status longcat --language en
python -m scripts.common_voice.tokenizer_view produce longcat \
  --language en \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5
```

`status` 是只读操作。`produce` 对完整 source universe 工作，复用 compatible staging，并只对
缺失 index 调 provider；连续完成数量达到 `commit_samples` 后，新 sample coverage 原子变为可读。
active producer、损坏或不兼容的 root/state 都直接报错，不会静默 fallback。

location-neutral job wrapper：

```bash
jobs/common_voice/tokenizer/longcat.sh --language en --devices cuda:0 cuda:1
```

wrapper 只 source `jobs/env.sh` 并调用上述真实 Python 入口；GPU 可见性由调度器或提交命令
负责。
