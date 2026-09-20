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

每一层 `filter()` 的 decision producer 都扫描完整 source universe；连续调用会按声明顺序追加
committed stage，并以 ordered intersection 形成下游逻辑视图。`tokenize()` 始终把完整 source
universe 作为 materializer 的 `dataset_factory`；所有过滤组合共享同一个物理 token store、
`dataset_id` 和 `input_id`。`selection_factory` 在 `open()` / `open_live()` 时按稳定 `sample_id`
把各自的 decision intersection 投影到 token universe。

```python
from zhuyin.datasets.common_voice import CommonVoice

source = CommonVoice(root="/data/common_voice", language="en", split="train")
source.quality_decisions().produce(device="cuda:0")
source.tokenize("longcat").produce(max_new_samples=1024, commit_samples=256)
tokens = source.quality().tokenize("longcat")
token_rule.bind(dataset_factory=source.tokenize("longcat").load).produce(device="cpu")
with tokens.filter(token_rule).load() as dataset:
    sample = dataset[0]
```

`quality()` 复用 Workspace 发布的通用 speech-quality rule；Common Voice 的 default audio 与
default text 是它的一路输入。该规则检查 CHRF、UTMOS 和 peak amplitude，但
`max_duration_seconds` 与 `max_seconds_per_text_unit` 都是 `None`，不会因语音长或文本短拒绝样本。
`quality_decisions()` 与 `.quality().load()` 使用同一个 path-independent concrete source
identity，因此 producer 和 reader 不会落入不同 decision cache。

`CommonVoice(...).tokenize("longcat")` 使用 AnyTrain 的 native LongCat contract：
`AudioView.LONGCAT` 的值是包含 `semantic` 和 `acoustic` 的 mapping。末端 token filter 扫描完整
token universe，并继续只在读取边界投影；source speech filter 也遵循相同规则。两个 filter
pipeline 即使选择不同的 accept 集，也会复用同一个完整 token universe。

`CommonVoice(...).tokenize("dac")` 使用默认 44.1 kHz / 8 kbps DAC contract：
`AudioView.DAC` 是 shape 为 `[frame, 9]` 的 frame-code tensor，列名依次是
`rvq_0...rvq_8`，每路 vocabulary 为 1024。它与 LongCat 使用相同的 materialized-view
lifecycle，但拥有独立 provider identity、canonical store 和 staging root。

workspace 只允许已经验收的 `bicodec`、`dac`、`glm4` 和 `longcat` binding。静态 structured stream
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
显式重复调用。即使从过滤后的 `TokenizedView` 调用，`produce()` 和 `status()` 仍描述共享的完整
物理 token store；filter 只影响 `open()` / `open_live()` 的返回行。filter 同样为输入 committed
prefix 产生一一对应的 decision；未完成的 decision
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
  `AudioView.LONGCAT`；DAC 对应 `AudioView.DAC`。所有 view 都保留
  `AudioMeta.DURATION`、`AudioMeta.SPEAKER_ID` 和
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
只参与物理隔离，不进入 source、provider 或 transform identity。过滤与未过滤资源都使用逻辑
split 作为 `dataset_id`，并共享完整 source 的 token `input_id`。filter pipeline identity 只标识
decision selection；它不进入 token materializer provenance。

Common Voice `input_id` 由 source schema revision、corpus version、split 和有序 language
selection 计算，不含绝对路径；同一份 corpus 移动到另一个目录仍得到相同 identity。ready 路径会
构造一次轻量 source spec 来计算 token identity 和 decision source contract，但不会读取 sample，
也不会加载 LongCat。因而 source metadata/spec 必须仍可解析。

需要先加载 source、随后构造派生 identity 的 workflow 应先调用 `CommonVoice.freeze()`；返回对象会
固定当前发现的 `cv-corpus-*` 目录，避免运行期间新增 corpus version 造成 source/identity 漂移。

tokenizer `provider_id` 是全局 AnyTrain backend 与 AnyDataset adapter provenance，不写入 sample，
也不包含 dataset、filter、sample、device、cache 或物理路径。当前 `longcat` 固定到：

```text
artifact: meituan-longcat/LongCat-Audio-Codec
revision: 5c2493c6c68959bd9ad4b06cc3df9292fc1d670f
schema:   semantic_acoustic
```

provider factory 只有在 `produce` 真正需要生成时才 lazy import AnyTrain、核验 registry
identity 和静态 audio spec，再加载模型。ready store 和 `status` 路径都不加载 tokenizer。

DAC 固定到官方 `44khz` / `8kbps` / `0.0.1` checkpoint。AnyTrain 当前没有发布该文件的
SHA-256 metadata，因此 workspace 不启用 unsafe download。生产前必须把已独立校验的 checkpoint
预置为 `$ANYTRAIN_HOME/dac/weights_44khz_8kbps_0.0.1.pth`；文件缺失时 producer 明确失败。
`environments/profiles/dac/install.sh` 只安装固定的 runtime 依赖，不下载模型文件。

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

header scan 使用 workspace 直接依赖的 PyAV 读取音频流元数据，不解码 waveform；优先使用容器
报告的正 `frames`，否则用 `duration` 和 `time_base` 推导。容器时长不能精确换算成整数 frame
时向上取整，避免低估 batching cost；文件没有音频流或缺少可用帧数/有限时长元数据时直接失败，
不回退到完整解码或猜测时长。

## Status and production

普通训练访问不保证 sampler 覆盖全部 source index，因此不会自动推进物化覆盖。使用统一
tokenizer workflow 查询覆盖度或显式补齐：

```bash
python -m scripts.common_voice.tokenizer_view status longcat --language en
python -m scripts.common_voice.tokenizer_view produce longcat \
  --language en \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5
python -m scripts.common_voice.tokenizer_view status dac --language en
python -m scripts.common_voice.tokenizer_view produce dac \
  --language en --device cuda:0
```

`status` 是只读操作。未过滤 `produce` 对完整 source universe 工作；过滤 `produce` 只对固定
selection 中缺失的 logical position 调 provider。两者分别复用 compatible staging，连续完成数量
达到 `commit_samples` 后，新 sample coverage 原子变为可读。
active producer、损坏或不兼容的 root/state 都直接报错，不会静默 fallback。

location-neutral job wrapper：

```bash
jobs/common_voice/tokenizer/longcat.sh --language en --devices cuda:0 cuda:1
```

wrapper 只 source `jobs/env.sh` 并调用上述真实 Python 入口；GPU 可见性由调度器或提交命令
负责。

### Read-only cost boundary

The validated sidecar implements `get(index)` for AnyDataset's current
`CostSource` protocol. Tuples and callbacks are no longer accepted by
`TokenizedView.produce(costs=...)`. Generate sidecars independently before
starting cost-aware materialization; omitted output/cost-file paths resolve
through the shared cost cache and frozen source identity. See
[repository refactor commands](../refactor/repository.md#cost-生成与消费).
