# 模块与调用入口

本文回答两个问题：每个公开模块负责什么，以及调用方应从哪里进入。带 `_` 的模块、
`scripts` helper 和 store 内部目录都不是下游 API。

## 入口选择

| 需求 | 入口 | 返回或效果 |
| --- | --- | --- |
| 解析机器位置与共享根 | `zhuyin.env` | `Location` 或 `Path`，默认不改环境 |
| 获取已发布数据逻辑对象 | `zhuyin.datasets.<resource>` | 惰性 AnyDataset 或不可变资源链 |
| 选择可复用语音质量规则 | `zhuyin.datasets.speech_quality` | profile、阈值和 immutable rule identity |
| 测量尾部/标点后静音 | `zhuyin.analysis.pause` | VAD span、对齐归因和双口径方差汇总 |
| 检查/发布固定模型 snapshot | `zhuyin.models` | `ArtifactStatus` 或 ready `Path` |
| 加载已发布 audio BPE | `zhuyin.tokenizers.audio_bpe` | 校验后的 `CodecBPE` |
| 枚举原子 materialized 资产 | `zhuyin.assets` | 声明和只读 status catalog |
| 生产、审计或迁移资产 | `python -m scripts...` | 显式写入 workflow |
| 在目标机器提交固定任务 | `jobs/.../*.sh` | 先组合 `jobs/env.sh`，再调用一个 Python 入口 |

## `zhuyin.env`

`location()`、`static_home()`、`dynamic_home()`、`datasets_home()`、`asset_root()`、
`asset_format()`、`train_home()` 和 `filter_cache_roots()` 只解析值。只有 `context()` 会在
上下文内临时修改环境。

物理路径的事实来源是 `src/zhuyin/_locations/` 下的 YAML：每个 location 一个
`<location>.yaml`（顶层 `static` / `dynamic` / `code`、探测 `marker`、`filter_cache_roots`，
以及只覆盖差异的 `assets`），跨 location 复用的逻辑资产在 `assets.yaml` 里用
`parent`（`static` / `dynamic`）+ `relative` 声明一次，可选 `format` 命名该 location 保存的
存储变体。解析优先级固定为：显式参数 > 环境变量（`LOCATION` / `STATIC_HOME` /
`DYNAMIC_HOME`）> YAML 默认；`relative` 写成绝对路径表示该 location 把资产放在两个 home
之外。资源模块只负责把 tokenizer、language、split、lineage 这类语义参数接到解析出的根后面。

只存在于部分机器的资产用 `locations: [<location>...]` 限定：这类声明可以不写
`parent` / `relative`，由被列出的 location 在自己的文档里给出物理位置（通常是绝对路径），
在其他 location 上解析会明确报错而不是猜一个路径；`locations` 只能写在 `assets.yaml` 的基
声明里，location 覆盖不能新增或收窄它。当前没有资产使用该机制，声明和报错路径保留给只在
个别机器上存在的专用挂载。

数据入口由资产声明记录：`entrance` 写 workspace 入口的点分方法名（例如
`zhuyin.datasets.emilia.Emilia.tokenize`），`parameters` 以参数名为 key 记录该入口的调用参数
——固定值表示这个资产把它钉住，`null` 表示由调用方提供；`entrance` 是逻辑事实，location 只能
覆盖 `parameters`，不能改 `entrance`。没有 `entrance` 的资产（cache、模型目录、scratch、纯物理
根）只表示位置，不表示数据入口。`asset_root()` 给物理根，`asset_entrance()` / `asset_parameters()`
给入口签名；某个 producer（例如一次 BPE 训练）实际用的参数值留在它自己的 job 或 config 里。

**一类资产共用一个入口**：published 视图、它的 staging、以及同一资源族的不同变体都指向同一个
入口，靠 `parameters` 区分（例如 `emilia/tokenized` 与 `emilia/tokenized/staging` 都用
`Emilia.tokenize`）。因此入口只按参数取数/落盘，**不在入口里写死自己服务哪一个资产变体**；
资产身份、`kind`、版本和 lineage 这类事实由写入时的 manifest 和资产声明记录，读取侧从那里读回，
入口不生成常量。全量云盘与本机 ring 片段的存储契约（chunk catalog、租约、写回边界）见
[`virtual-disk.md`](virtual-disk.md)。

```python
from zhuyin.env import asset_entrance, asset_parameters, asset_root, train_home

token_root = asset_root("common_voice/tokenized")  # 位置无关的物理根
isolated = asset_root("common_voice/source", root="/scratch/common_voice")  # 显式覆盖
entrance = asset_entrance("emilia/tokenized")  # 数据入口签名
parameters = asset_parameters("emilia/tokenized")  # 参数名 -> 固定值 / None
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

## `zhuyin.datasets.unist`

`UniST` 固定当前已下载的 `cmots/UniST` revision，并复用 AnyDataset 的 canonical row parser；
`load()` 打开已发布的 `all-fields-nonempty` 选择，返回包含 source/target 文本和 GLM4、BiCodec
token view 的样本，不含 waveform。

`decode_bicodec(root=None)` 是在其上独立物化的 waveform view，再往下派生
`pre_vq(...)`（teacher 层与 codebook 目标，见 `zhuyin.datasets.unist_pre_vq`）和
`glm4_input_features(...)`（Whisper input features，见 `zhuyin.datasets.unist_glm4_fe`）。
三层都把显式 `root` 当输出根，缺省时由 `asset_root()` 的 `unist/reconstructed` 与
`unist/reconstructed/staging` 声明解析；staging 是可丢弃的物化中间面，声明在 scratch 侧
（`parent: dynamic`），发布目录才落在永久 home。location 需要别的布局时只覆盖自己的声明。

```python
from zhuyin.datasets.unist import UniST

waveform = UniST(split="train").decode_bicodec()
targets = waveform.pre_vq()
features = waveform.glm4_input_features()
```

两个重建阶段的性能入口是 `scripts/unist/reconstruction_profile.py`，用 `waveform` 与 `glm4`
两个子命令分别测量 BiCodec detokenizer 和 GLM4 padded-batch provider；job 提交用
`jobs/unist/profile_waveform.sh`（profile `bicodec`）和 `jobs/unist/profile_glm4.sh`
（profile `glm4`），报告默认写入
`$DYNAMIC_HOME/debug/unist-reconstruction-profile/<stage>/`，可用
`UNIST_RECONSTRUCTION_PROFILE_ROOT` 覆盖。GLM4 阶段只读已经提交的 waveform 前缀，缺数据时按
`--waveform-timeout` 等待，不自己物化 waveform。

## `zhuyin.datasets.wmt19`

`WMT19` 是原生文本链起点；`translations()` 是 generated-translation 链起点。二者是不同的
物理 universe，不应通过路径或隐式 fallback 互相替代。

`load_legacy_model_v2(labels=...)` 只读已就绪的 model_v2 filter generation 接受集，不打开
decision view；它保留给历史 catalog 的读取，新链路用 `with_policy(...)`。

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
`zhuyin.datasets.seed_tts.SeedTTS` 提供 pinned Seed-TTS prompt 集（默认 `test_zh`），
`tokenize()` 只对 SOURCE prompt 波形派生 token view 并保留双侧文本。
`zhuyin.datasets.streaming_s2tt.StreamingS2TT` 提供可增量提交的 S2TT target store：`produce()`
逐段写入并在 `seal()` 前用 `load(allow_scan=...)` 读取已提交前缀。

后两者的 token/target 与 staging 根来自 `asset_root()` 的 `seed_tts/tokenized*` 与
`s2tt/streaming*` 声明；它们最早落地时 dynamic 挂载配额紧张，所以 staging 声明默认
落在 static home，空间充裕的 location 只需覆盖对应条目。

`CoVoST2` 也提供 `tokenize()`（对 SOURCE 波形派生 token view 并保留双侧文本），token 与
staging 根来自 `covost2/tokenized*` 声明；`zhuyin.datasets.asr_recovery` 在 CoVoST2 token
store 之上重建被 ASR 判定分歧的音频，seal 目录来自 `asr_recovery/covost2` 声明。
`CoVoST2.tokenize_with_hotwords()` 在 token view 之上读时挂载按 `sample_id` 锚定的热词表，
返回的视图本身就是数据集，见 [CoVoST 2](datasets/covost2.md)。

`zhuyin.datasets.realsi.RealSI` 与 `zhuyin.datasets.centralized_asr.CentralizedASR` 目前只保留
资源和参数契约（方向、数据集名、style）：两者的源数据与 token store 已不可用，`tokenize()` /
`load()` 会明确报错，重新取得数据前不要接入任务。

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

`Emilia` 在 `load()`/`tokenize()` 之外还派生 `asr_agree()`（Qwen3-ASR 与原文的双重表决
decision 阶段，`zhuyin.datasets.emilia_asr_agree`）、`pre_vq(...)`（GLM 编码器 pre-VQ target）
和 `glm4_input_features(...)`（Whisper input features），后两者分别由
`zhuyin.datasets.emilia_pre_vq` / `zhuyin.datasets.emilia_glm4_fe` 承载，物理根来自
`asset_root()` 的 `emilia/pre_vq` 与 `emilia/glm4_input_features` 声明，显式 `root` 仍优先。

`Emilia` 的 `subset` 默认跟随上游 AnyDataset 的 `all`，不修改进程环境。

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

## GLM 特征读取与生产边界

Emilia / UniST 的 `pre_vq()` 和 `glm4_input_features()` 返回只读资源，保留
`open()`、`status()`、路径解析及已有 oracle 读取能力。生产入口分别是：

- `scripts.emilia.pre_vq_targets.produce(resource, ...)`
- `scripts.unist.pre_vq_targets.produce(resource, ...)`
- `scripts.emilia.glm4_input_features.produce(resource, ...)`
- `scripts.unist.glm4_input_features.produce(resource, ...)`

Python producer 调用从 `resource.produce(...)` 改为上述函数；原有 job 和 CLI 参数不变。
加载包不导入 `scripts`。GLM 中间特征实现由 `anytrain.audio.codec.glm4.features` 持有；
`zhuyin.tokenizers.glm4_pre_vq` 保留原公开导入和 workspace 模型装配函数。

三个特征 store 保留现有 manifest、JSONL 和 tensor shard 格式。共享提交实现来自
`anytrain.audio.codec.shards`：`index.jsonl.commit` 记录已持久化的索引字节数，reader
只读取该前缀，writer 下次追加时丢弃未提交尾部。没有该记录的历史完整 JSONL 仍可读取；
没有提交记录的损坏尾行会明确报错，不猜测修复。

Emilia pre-VQ 与 teacher layers 另有共同的 `paired-prefix.json`。两个分片都持久化后
才发布共同样本数；资源 reader 只暴露这个共同前缀。中断后 producer 持有两边 writer lock，
验证共同前缀的 sample ID、source index 与 semantic length，再回退未发布索引尾部并重新生成。
旧 store 首次使用共同的已对齐前缀。恢复会显式告警；已有分片不删除，已打开的 reader
仍能读取原不可变 payload。单独直接打开底层 store 不提供跨 store 的共同快照保证。

特征 manifest 比较忽略 `materializer` 中的执行时间和代码出处，保持语义字段严格相等；
因此重启或非语义代码调整不会阻止续写。GLM extraction implementation ID 保持原值。
