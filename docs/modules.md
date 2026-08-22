# 模块与调用入口

本文回答两个问题：每个公开模块负责什么，以及调用方应从哪里进入。带 `_` 的模块、
`scripts` helper 和 store 内部目录都不是下游 API。

## 入口选择

| 需求 | 入口 | 返回或效果 |
| --- | --- | --- |
| 解析机器位置与共享根 | `zhuyin.env` | `Location` 或 `Path`，默认不改环境 |
| 获取已发布数据逻辑对象 | `zhuyin.datasets.<resource>` | 惰性 AnyDataset 或不可变资源链 |
| 选择可复用语音质量规则 | `zhuyin.datasets.speech_quality` | profile、阈值和 immutable rule identity |
| 检查/发布固定模型 snapshot | `zhuyin.models` | `ArtifactStatus` 或 ready `Path` |
| 加载已发布 audio BPE | `zhuyin.tokenizers.audio_bpe` | 校验后的 `CodecBPE` |
| 枚举原子 materialized 资产 | `zhuyin.assets` | 声明和只读 status catalog |
| 生产、审计或迁移资产 | `python -m scripts...` | 显式写入 workflow |
| 在目标机器提交固定任务 | `jobs/.../*.sh` | 先组合 `jobs/env.sh`，再调用一个 Python 入口 |

## `zhuyin.env`

`location()`、`static_home()`、`dynamic_home()`、`datasets_home()`、`train_home()` 和
`filter_cache_roots()` 只解析值。只有 `context()` 会在上下文内临时修改环境。

```python
from zhuyin.env import datasets_home, train_home

raw_root = datasets_home()
run_root = train_home("speech-to-speech")
```

Shell 任务只 source `jobs/env.sh`。它先推断 `LOCATION`，再选择/激活 Conda，最后导出 cache
和资源默认值；下游项目不要同时 source 两层 env。

## `zhuyin.datasets.common_voice`

`CommonVoice` 以 `language + split` 表达一个逻辑 source；`filter()` 追加 decision selection，
`quality()` 复用发布的无长度限制 speech-quality rule，`tokenize()` 派生对齐 token view。
`quality_decisions()` 和 `TokenizedView.produce()` 是对应写入入口。token view 的
`open()` 固定当前 committed prefix，适合训练在每个 epoch 重开；`open_live()` 在同一 reader
内追随新 commit，`load()` 是 `open()` 的兼容别名。

```python
from zhuyin.datasets.common_voice import CommonVoice

source = CommonVoice(language="zh-CN", split="train")
raw = source.load()
source.quality_decisions().produce(device="cuda:0")
tokens = source.quality().tokenize("longcat").open()
status = source.quality().tokenize("longcat").status()
```

默认 token store 为
`$STATIC_HOME/datasets/common_voice_tokenized/<tokenizer>/<language>/<split>`。多语言物理扫描属于
`anydataset.presets.CommonVoice(languages=...)`；workspace 的处理资源始终一语言一仓。
所有 source filter 共享这一份完整 token store；过滤后的 token view 只在读取时按稳定
`sample_id` 投影对应 decision selection。

生产入口：

```bash
python -m scripts.common_voice.tokenizer_view status longcat --language en
python -m scripts.common_voice.tokenizer_view produce longcat \
  --language en --devices cuda:0 cuda:1
```

## `zhuyin.datasets.wmt19`

`WMT19` 是原生文本链起点；`translations()` 是 generated-translation 链起点。二者是不同的
物理 universe，不应通过路径或隐式 fallback 互相替代。

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import WMT19
from zhuyin.datasets.wmt19 import translations

source = WMT19(split="train")
raw = source.load()
accepted = source.with_policy().load()

# Current translation-to-speech mainline.
speech = (
    translations()
    .direction(source=Lang.ZH, target=Lang.EN)
    .synthesize("qwen")  # defaults to cycle_v3
)
quality_speech = speech.quality("generated").load()
quality_tokens = speech.quality("generated").tokenize("bicodec").load()
```

WMT19 translation-to-speech 的当前生产主线固定为：Qwen3 translation、model-v2 translation
selection、Qwen `cycle_v3` waveform、通用 `generated` speech-quality decisions，再到共享 tokenizer view。
`synthesize("qwen")` 默认解析为 `cycle_v3`；旧 lineage 必须显式传 `qwen_lineage=`。

transform 与 selection 分开：`cycle_v3` waveform 的物理输入已经是 model-v2 translation
`accept` selection；speech-quality job 再为完整 waveform universe 发布 decision。
`.quality("generated")` 只在读取边界选择 speech-quality `accept`，不会改写 translation selection，也不会
创建另一份 waveform 或 tokenizer store。
`generated` profile 在共享 CHRF、UTMOS 和 peak-amplitude 检查之上，拒绝任一音频 role 超过
60 秒或 `seconds-per-text-unit` 超过 1.0 的样本；它不绑定 WMT19 或任何训练实验。

```bash
# Follow the growing cycle_v3 waveform branch and publish quality decisions.
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
```

`quality_decisions("generated")` 是 decision 的写入/状态入口；`.quality("generated")` 是消费入口。`follow` 持续追随
growing waveform，`audit --samples N` 验收固定前缀，`status` 只读。普通 consumer 不应直接调用
`produce()`。生产阶段、输入输出和权限矩阵见
[`../WORKFLOW.md`](../WORKFLOW.md)，完整资源契约见 [`datasets/wmt19.md`](datasets/wmt19.md)，
Qwen lineage 见 [`datasets/wmt19/qwen_tts.md`](datasets/wmt19/qwen_tts.md)。

## 其他 dataset 模块

`zhuyin.datasets.covost2.CoVoST2` 提供 pinned S2TT 验证集，默认 `zh -> en validation`；
`zhuyin.datasets.libritts.LibriTTS` 提供 pinned TTS 验证集，默认 `dev-clean`；
`zhuyin.datasets.emilia.Emilia` 提供官方 gated Emilia 多语言语音入口；
`zhuyin.datasets.unist.UniST` 提供英中配对 GLM4/BiCodec token 入口。UniST 的 `load()` 只打开
已经发布的固定 selection；在线入口不执行过滤，也不提供 raw/随机过滤 API。

```python
from zhuyin.datasets.covost2 import CoVoST2
from zhuyin.datasets.emilia import Emilia
from zhuyin.datasets.libritts import LibriTTS
from zhuyin.datasets.unist import UniST

s2tt = CoVoST2().load()
tts = LibriTTS().load()
multilingual_speech = Emilia(language="zh", subset="emilia").load()
paired_codec_tokens = UniST(split="train").load()
```

## `zhuyin.models`

`Artifact.path()` 和 `status()` 只读；`ensure()` 才可能下载并原子发布。调用方声明 repo 时必须
固定 40 位 commit revision，不能把裸 Hub cache 当 ready artifact。

```python
from zhuyin.models import QWEN_TRANSLATION

print(QWEN_TRANSLATION.status())
path = QWEN_TRANSLATION.ensure(local_files_only=True)
```

## `zhuyin.tokenizers.audio_bpe`

`Artifact` 描述一个固定 audio-token BPE 契约。`path()` 解析位置，`validate_manifest()` 只验收，
`load()` 在 manifest、source、trainer 和 state 全部匹配后返回 AnyTrain `CodecBPE`。

## `zhuyin.assets`

`builtin_materialized_asset_catalog()` 用于观察工具枚举可独立检查的原子资产。它只构造资源并调用
`status()`，不替代数据集 loader，也不负责生产。日常查看使用：

```bash
python -m scripts.assets.observe --level status
python -m scripts.assets.observe preview datasets/common_voice \
  language=en split=train sample_index=0
```

## `scripts` 与 `jobs`

`scripts` 是唯一真实 workflow：参数解析、状态报告、生产和审计。`jobs` 只固定 runtime profile、
任务 identity 与常用执行参数，并在末尾保留 `"$@"`。Python 调用方读取逻辑对象时不要 import
`scripts`；需要写入资产时不要从 `src` loader 隐式触发生产。
