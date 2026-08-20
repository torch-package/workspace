# WMT19

## 当前主线与文档边界

WMT19 translation-to-speech 的 canonical 生产链是：

```text
raw WMT19
  -> Qwen3 generated translation
  -> model-v2 translation accept selection
  -> Qwen cycle_v3 paired waveform
  -> speech-quality decisions
  -> shared tokenizer views
```

`cycle_v3` 使用 selected-input `model-v2-selection-v1` lineage 和 vLLM-Omni provider，是新生产、
质量过滤和 tokenizer 任务的默认 Qwen lineage。`cycle_v2` 是显式 PyTorch rollback；`cycle_v1`
和 `random_v2` 是历史 full-universe 资产。旧 lineage 仍可显式读取，但不属于当前主线。

本文定义 WMT19 公开资源链以及 transform/selection/identity 边界。可执行阶段见
[`../../WORKFLOW.md`](../../WORKFLOW.md)，Qwen provider、speaker-grid 和 validation 细节见
[`wmt19/qwen_tts.md`](wmt19/qwen_tts.md)。`docs/experiments/results/` 只记录实验发生时的配置，
不覆盖本文的当前默认值。

## 原生 WMT19 与 source-owned 视图

原生 WMT19 可以直接构造不可变 source-owned speech/token 链。这条链与 generated-translation
`cycle_v3` 主线是两个不同的物理 universe：

```python
from zhuyin.datasets.wmt19 import WMT19

source = WMT19()
speech = source.synthesize()  # CosyVoice 3
tokens = speech.tokenize("longcat")

# Each call handles a bounded amount of new work; producer jobs repeat explicitly.
speech.produce(max_new_samples=1024, commit_samples=256)
tokens.produce(max_new_samples=1024, commit_samples=256)

text_rule.bind(dataset_factory=source.load).produce(device="cpu")
speech_rule.bind(dataset_factory=speech.load).produce(device="cpu")
token_rule.bind(dataset_factory=tokens.load).produce(device="cpu")

selected_tokens = (
    source.filter(text_rule)
    .synthesize("cosyvoice3")
    .filter(speech_rule)
    .tokenize("longcat")
    .filter(token_rule)
)
with selected_tokens.load() as dataset:
    sample = dataset[0]
```

原生 WMT19 validation 可以直接使用当前 Qwen3-TTS vLLM-Omni backend，不经过 generated
translation 或 translation-quality selection：

```python
validation = WMT19(split="validation").synthesize(
    "qwen",
    local_files_only=True,
    max_concurrency=4,
)
validation.produce(device="cuda:0", batch_size=4, commit_samples=64)
```

该 split 固定为 3,981 条 WMT source/target pair。每条 pair 按稳定 index 在 `vivian` / `ryan`
之间 cycle，source/target 使用同一 speaker，并原子写成一条 paired speech sample；它不是
speaker-grid，也不会把 role 或 speaker 展成额外 dataset row。规范 waveform 路径是
`$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation`，后续
`.tokenize("bicodec")` / `.tokenize("glm4")` 继续保持相同 3,981-row lineage。

这里的 transform 和 selection 是两层契约：

- WMT 文本 filter 会扫描完整原生 WMT19 universe。
- 普通 source-owned TTS 和 tokenizer 都物化各自完整的物理输入 universe；filter selection 不进入
  transform path、provider identity 或输出目录。
- speech filter 扫描物理 waveform universe，token filter 扫描物理 token universe；两者都只在
  读取边界按稳定 `sample_id` 投影。
- 不同 filter pipeline 即使 accept 集不同，也共享相同 waveform/token store；ordered intersection
  只定义最终逻辑 view。
- Qwen translation-speech 的 model-v2 selected-input lineage 是显式资源边界：它先定义 waveform
  universe；该 waveform 上的 speech-quality filter 仍与 tokenizer 并行，不再派生第二份 token store。

每次 `load()` 都只打开调用时的固定 committed prefix；epoch 结束后重新调用入口即可
看到新 prefix，旧 dataset 不会在 epoch 内变长。`status()` 可选地报告当前 committed coverage；
模型、设备、staging writer 和 producer lease 只属于显式 `produce()` 任务；consumer 永远不会因为首次访问
而成为 producer。

materializer 和 filter 都是一进一出：前者为每个输入 sample 增加 view，后者为每个输入 sample
增加 decision；两者都保持数量、顺序和 `sample_id`。`FilterRule.bind().produce()` 每次处理一段
尚未完成的输入 coverage，`load()` 不运行 predicate。decision 默认选择 `accept`，可通过
`DecisionView.select(...)` 改选标签而不重跑 filter。

默认 provider 是 `cosyvoice3`。新 store 使用 provider-neutral speech 资源族，view 是独立目录，
split 是 canonical leaf；显式 `provider="moss"` 仍保留原有 legacy 路径和 identity：

```text
$STATIC_HOME/datasets/wmt19/speech/cosyvoice3/waveform/train
$STATIC_HOME/datasets/wmt19/speech/cosyvoice3/longcat/train

$DYNAMIC_HOME/anydataset/materialize/wmt19/speech/cosyvoice3/waveform/train
$DYNAMIC_HOME/anydataset/materialize/wmt19/speech/cosyvoice3/longcat/train

# Explicit legacy provider only.
$STATIC_HOME/datasets/wmt19/moss_tts/waveform/train
$STATIC_HOME/datasets/wmt19/moss_tts/longcat/train
```

不能让 waveform canonical store 本身再包含 `longcat` 子 store：AnyDataset 替换 canonical root
时需要原子替换该目录，这样组织会让两个 store 互相覆盖。因此这里没有含糊的 `base`，而是
明确使用 `waveform` 与 tokenizer 名作为 sibling view。`synthesize(root=...)` 的 `root` 是已选
provider 的资源族目录；`tokenize(root=...)` 仍表示该 token view 的精确 canonical store。

filter 不进入 transform path、TTS provider identity 或 audio-tokenizer provider identity，因此改变
source/speech selection 不会复制 waveform/token store。CosyVoice `provider_id` 描述 AnyTrain
backend、模型版本、生成参数、seed prompt identity 和 AnyDataset paired-reference adapter；LongCat
与 DAC 都复用 Common Voice 使用的全局 AnyTrain tokenizer descriptor。WMT token view 使用可静态推导的
显式 `input_id`：它由 pinned WMT source `Spec.id`、TTS provider semantic identity 和
paired-waveform recipe contract 组成，
不需要打开 WMT 数据，也不受 selection、物理 root 或执行 device 影响。waveform/token store
都显式使用逻辑 split 作为 `dataset_id`，所以 exact custom root 的 basename 不会改变 universe
identity。

CosyVoice2/3 默认模型分别是 `FunAudioLLM/CosyVoice2-0.5B` 和
`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`，并分别固定到 revision
`eec1ae6c79877dbd9379285cf8789c9e0879293d` 与
`29e01c4e8d000f4bcd70751be16fa94bf3d85a18`。source 使用固定 seed audio + prompt text 做
zero-shot 合成；
target 再使用 pair-local 的 generated source waveform + source text。seed audio 通过
`prompt_audio=...` 或 `COSYVOICE_PROMPT_AUDIO` 提供，缺失时在模型加载前明确失败。物理音频路径
不进入 provider identity；调用方必须用稳定 `prompt_id` 描述音频内容，并在内容变化时更新它。
Qwen-TTS 与 MOSS 不是该链的默认 provider；显式 `provider="qwen"` 固定到当前
Qwen3-TTS vLLM-Omni + Opus paired backend，MOSS 继续保留 legacy identity。已有 store 和显式
provider 入口不会被删除或静默迁移。

CosyVoice 上游没有端到端的 `list[str]` batch API。`load_vllm=True, max_concurrency=N`
会并发提交最多 `N` 个上游标量请求，让 vLLM request queue 对 LLM 阶段做
dynamic batching；Flow/HiFT 仍逐条解码。source-owned `speech.produce()` 未显式传
`batch_size` 时使用 `max_concurrency`，显式值优先。`max_concurrency` 是执行参数，不进入
provider/store identity；大于 1 时必须同时启用 vLLM。RTX 4090 D 实测两版都以
`max_concurrency=4` 为生产起点，并发 8 因非 LLM 阶段和线程竞争而回退；不同设备应重新
测量。完整数据见
[`014-wmt19-cosyvoice-vllm-concurrency.md`](../experiments/results/014-wmt19-cosyvoice-vllm-concurrency.md)。

动态入口的 split 同时是 canonical store leaf，只接受单个相对 Hugging Face split expression。
`train[:100]` 这类 slice 合法；绝对路径、`.`、`..`、正反斜杠路径会直接拒绝。

历史 `$STATIC_HOME/datasets/wmt19_tts/{base,longcat,...}` prepared-store loader、selection 和
维护 workflow 已删除。新的 `.tokenize("longcat")` 只使用 AnyTrain native
semantic/acoustic contract 与当前 provider 的 canonical sibling view；不会搜索、迁移或
fallback 到旧目录。

## US colddata MOSS-TTS compatibility

美国 colddata 中仍保留一份已经停止维护的旧 MOSS-TTS sharded CSV export。它不是当前
`WMT19` universe 的派生视图，不能参与 `.synthesize()`、`.tokenize()`、filter 或生产流程。
开发机上抽查的 `source/id` 和 `target/id` 形如 `wmt19_clean/train/...`，因此这批资产的
lineage 明确是早期 `wmt19_clean` 文本加 MOSS-TTS 生成；这不等同于当前 pinned raw WMT19
source，也不应尝试按 sample id 与当前 universe 重新对齐。
仅当 `LOCATION=us` 时，使用显式的独立入口读取：

```python
from zhuyin.datasets.wmt19.us_moss_tts import us_moss_tts

legacy = us_moss_tts()
```

默认根固定为
`/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export`。该入口只读，
不会回退、迁移或试图和 canonical WMT19 样本对齐；历史动态目录中的音频引用仅在读取时重写到
同一 colddata export。模块是美国专属弃用兼容层，未来合并无需保留它。

原生 WMT19 文本对入口位于 `zhuyin.datasets.wmt19.wmt19`，与准备后的
`wmt19_tts` 物理 store 分开：

```python
from zhuyin.datasets.wmt19 import wmt19

train = wmt19.load()
validation = wmt19.load(split="validation")
model_train = wmt19.load(filter=wmt19.Filter.MODEL_V1)
high_recall_train = wmt19.load(filter=wmt19.Filter.MODEL_V2)
raw = wmt19.raw()
```

## Qwen machine translation

全量双向 Qwen 翻译是 workspace 管理的独立物理资源。生产覆盖固定 revision 的 raw WMT19
universe；质量规则只在 fixed read 时投影 selection，不会减少或改变已经生成的样本：

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translation_speech_dataset, translations
from zhuyin.datasets.wmt19.translation import translation

both = translations().load()
zh_en = translations().direction(source=Lang.ZH, target=Lang.EN).load()
growing_en_zh = translations().direction(source=Lang.EN, target=Lang.ZH).open_live()
atomic_zh_en = translation(split="train", source="zh", target="en")
```

方向选择始终显式声明 `(source, target)`；target language 本身不是 branch identity。这样扩展到
多个 source 共享同一 target 的多语言资源时不会发生选择冲突。训练集合的 `directions` 同样是
有序 source/target pair 列表，顺序决定合并后的 branch namespace 顺序：

```python
training_data = translation_speech_dataset(
    directions=((Lang.ZH, Lang.EN), (Lang.EN, Lang.ZH)),
).load()
```

`load()` 捕获当前 committed segment prefix，并默认应用 WMT19 lightweight `accept`
selection。`.filter(None)` 可读取完整已生成 universe；`open_live()` 始终读取未过滤的增长分支，
因为 online filter publication 是独立阶段。

生成后的两个方向可分别绑定同一个 `model_v2` decision stage。两条 branch 最终都保持
`Role.SOURCE=zh`、`Role.TARGET=en`：`zh-en` 生成 TARGET，`en-zh` 生成 SOURCE，因此规则
不需要反转 role。decision producer 扫描各自完整的 committed branch，selection 只在
`open_live()` reader 边界生效：

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translations, wmt19

direction = translations(filter=None).direction(source=Lang.ZH, target=Lang.EN)
quality = wmt19.filter_rule(wmt19.Filter.MODEL_V2).bind(
    dataset_factory=direction.open_live,
    labels=wmt19.DEFAULT_FILTER_LABEL,
    metrics=True,
)
accepted_live = quality.open_live()
```

生产入口每次处理下一个缺失 committed fragment；追上当前翻译前缀后等待新 fragment，只有
translation source sealed 且 decision prefix 完整时才退出。第三条命令可在独立进程同时打开
两个方向并等待各自出现可读样本：

```bash
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch en-zh --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh read --branch both --samples 2
```

两个语言方向使用独立 job 和 producer lock。默认一次生产覆盖该分支的全部 remaining rows，
进程中断后从 committed 1024-row fragment 继续，不重复已经发布的 index：

```bash
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
jobs/wmt19/translation/qwen3.sh en-zh --device cuda:5
```

### Qwen `cycle_v3` translation speech

每个翻译方向继续派生为独立 speech branch。当前生产主线必须显式调用
`synthesize("qwen")`；Qwen lineage 未指定时解析为 `cycle_v3`。一个 speech sample 保留同一条
translation sample 的 source/target 文本，并原子增加两个 role 的 waveform，不把 role 或 speaker
展开成额外 dataset row：

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translation_speech_dataset, translations
from zhuyin.datasets.wmt19.translation_speech import translation_speech

resource = translations()
zh_en = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize("qwen")
en_zh = resource.direction(source=Lang.EN, target=Lang.ZH).synthesize("qwen")

zh_en_fixed = zh_en.load()
zh_en_live = zh_en.open_live()
en_zh_live = en_zh.open_live()
atomic_zh_en = translation_speech(split="train", source="zh", target="en")

# Training-facing fixed cycle_v3 prefix over both directions.
training_data = translation_speech_dataset(
    split="train",
    provider="qwen",
).load()
```

Qwen 从 `speaker_ids` 中为每条 pair 确定性选择一个 speaker，source/target 使用同一 speaker。
speech lineage 是独立逻辑参数，不从 `root` 推断：
`cycle_v1` 和 `random_v2` 都属于原始 `qwen3-0.6b` translation lineage，分别使用 cycle
assignment/v1 identity 和 seeded random assignment/v2 identity。`cycle_v2` 和 `cycle_v3`
都属于其 `model-v2-selection-v1` 子 lineage，并把 generated-translation model-v2 `accept`
selection 作为物理输入；前者保留 PyTorch/v3 identity，后者使用 vLLM-Omni/v4 identity。当前
canonical 默认选择 `cycle_v3`；复现 PyTorch selected-input 任务或更旧任务时必须显式传
`qwen_lineage="cycle_v2"`、`qwen_lineage="cycle_v1"` 或 `qwen_lineage="random_v2"`。
`en-zh` branch 的 source role 是 `Role.TARGET`、target role 是 `Role.SOURCE`，实现按 branch
契约解析角色，不假设固定方向。

provider-neutral API 仍支持 CosyVoice、MOSS 和 Spark，但它们不是当前 Qwen 生产主线。
CosyVoice 的 source 使用 `reference_audio` + `reference_text`，target 使用刚生成的 source
waveform + source text；自定义 seed audio 必须给稳定 `reference_id`。MOSS 不接受 speaker 参数：
它先无 reference 生成 source，再只对 target 使用 generated source reference。

所有 provider 的 store、dataset identity 和 provider identity 独立。显式传入同一个 `root`
时，Qwen 保持现有 `root/branches/...` 布局，reference-conditioned provider 使用
`root/<provider>/branches/...`，不会写入同一个 canonical store。

未显式传 `root` 时，Qwen translation-speech 先表达 translation lineage 和 branch，再表达
TTS lineage 与物理 view：

```text
wmt19/machine_translation/qwen3-0.6b/
  [model-v2-selection-v1/]
  branches/<direction>/text_to_speech/qwen/<speech-lineage>/
    waveform/<split>
    tokenizer/<codec>/<split>
```

这样路径中的每一级都说明下一级对象从哪个逻辑对象派生；speech-quality 等 read-time selection
不参与路径推导。非 Qwen provider 保持各自现有 resource/view 布局。显式
`tokenize(root=...)` 仍表示精确 token store，不再追加上述目录层级。

Hydra/外部 waveform 数据调用方使用 `zhuyin.datasets.wmt19:translation_speech_dataset`。当前
Qwen 主线必须传 `provider="qwen"`；provider-neutral 函数签名仍保留 CosyVoice3 默认值，不能把
这个 API 默认误解为生产 lineage 默认。每次 `load()` 捕获两个方向当前已提交的固定 waveform
prefix，并用方向 id 扩展 sample identity。每个 speech branch 可从同一 waveform prefix 派生
独立、对齐的 tokenizer view：

```python
speech = translation_speech(split="train", source="zh", target="en")
bicodec = speech.tokenize("bicodec")
glm4 = speech.tokenize("glm4")
dac = speech.tokenize("dac")

bicodec.produce(device="cuda:0", batch_size=24)
glm4.produce(device="cuda:1", batch_size=16)
dac.produce(device="cuda:2", batch_size=1)
training_data = bicodec.load()
```

三个 view 的 input identity 相同，provider identity 分开；训练侧可以按 sample id 对齐后合并
source 的 GLM4 semantic 与 BiCodec global，以及 target 的 BiCodec semantic/global。它只是两个原子 speech
branch 的训练便捷组合，不注册为额外资产；资产注册只覆盖带 `split/source/target` identity 的
`translation()` 和 `translation_speech()`。

DAC view 使用 44.1 kHz / 8 kbps 的 9 路 `rvq_0...rvq_8` frame-code contract；checkpoint
预置与安全下载约束和 Common Voice 相同。

`translation_speech(...)` 原子资产入口显式选择 Qwen，observer 因而报告环境入口解析出的
`qwen_lineage`；它不跟随 provider-neutral collection 的 CosyVoice3 默认值。

`(Lang.ZH, Lang.EN)` 表示 `zh-en`，`(Lang.EN, Lang.ZH)` 表示 `en-zh`。两个 speech branch 使用不同物理 root、
producer lock 和 committed watermark，可以分别放到不同设备生产。只有显式 Qwen provider 使用
`vivian` / `ryan`；`random_v2` 在未显式给 seed 时使用 `speaker_seed=0`，cycle lineage 不接受 seed。
reference-conditioned provider 不接受 speaker 参数。

Qwen 物理 segment 存 Ogg/Opus，控制已有 legacy 数据体积；CosyVoice、MOSS 和 Spark segment
直接存 waveform。`load()` / `open_live()` 对所有 provider 都返回 `AudioView.WAVEFORM`。只有 source/target 两个
音频都成功后，这条 sample 才会进入 committed prefix，因此 reader 不会看到半条 speech pair。
新 provider 资源的物理 waveform universe 已经只包含 model-v2 accept 翻译；`load()` 可再应用
speech-quality reader selection，`open_live()` 返回当前物理 waveform prefix 而不应用该 reader
selection。历史 `cycle_v1` / `random_v2` 保持旧的全量物理 store 和读取时翻译 projection。

Qwen `cycle_v3` 生产使用专用 wrapper；两个方向可以独立推进：

```bash
jobs/wmt19/qwen_tts/translation_speech.sh zh-en --device cuda:0
jobs/wmt19/qwen_tts/translation_speech.sh en-zh --device cuda:1
```

wrapper 显式传 `--provider qwen`，未覆写时选择 `cycle_v3`。PyTorch `cycle_v2` 和旧
`cycle_v1`/`random_v2` 任务必须显式传 `--qwen-lineage`；同时覆写 root 时也必须显式给
lineage，代码不会根据目录名猜版本。
每完成一个 `fragment_samples` fragment 就发布新的可读 segment；
`--speech-root` 和 `--speech-staging-dir` 只覆写物理位置。

`cycle_v3` paired provider 先为一个 materializer batch 生成全部 source，再以各自 source waveform
为 reference 生成全部 target；两个阶段各自利用 vLLM-Omni dynamic batching，不把 source 和 target
混成一个请求队列。当前默认是 concurrency 4、pair batch 4、
`gpu_memory_utilization=0.45`，且不设置 benchmark 使用的 `max_new_tokens` 上限。

`cycle_v3` 只消费 generated-translation model-v2 的 committed `accept` selection。
实际 model-v2 `DecisionView` 继续用原来的 `input_id=None` 绑定，避免移动正在运行的 decision cache；
rule、labels 和稳定 translation branch identity 形成单独的 selection ID，并进入 speech materializer
input ID。旧 full-universe lineage 不会被静默重解释或写入 selected-input store。

#### Speech-quality decision 与过滤

speech-quality wrapper 的文件名沿用 `audit.sh`。`follow` 是 growing `cycle_v3` branch 的生产模式；
它等待新 waveform commit 并持续发布可复用 decision，直到 source sealed。`audit --samples N`
确保并汇总一个固定前缀，`status --samples N` 只读检查覆盖度：

```bash
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 \
  --device cuda:0 --batch-size 16 --num-workers 1 --write-workers 1
jobs/wmt19/translation/speech/audit.sh status --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --samples 1000
jobs/wmt19/translation/speech/audit.sh audit --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --samples 1000 \
  --device cuda:0 --batch-size 16 --num-workers 1 --write-workers 1
```

`follow --once` 只处理当前可见窗口后退出；`--max-new-samples N` 为本次 follower 设置总增量预算。
这些执行参数不进入 decision identity。

`.quality("generated")` 选择 Workspace 通用的 generated-speech profile，不隐式改写 translation
resource 的 filter。该 profile 对每个 audio role 检查 CHRF、UTMOS 和 peak amplitude，并拒绝
duration 超过 60 秒或 seconds-per-text-unit 超过 1.0 的样本。规则 identity 不包含 WMT19 或
训练实验；WMT19 只提供物理 decision input identity。quality decision 直接扫描物理 speech store。
`tokenize(...)` 始终物化当前 speech store 已发布的完整 waveform universe；对
selected-input lineage，这个 universe 本身就是上游 translation filter 已发布的
`sample_id` 子集，而不是原始翻译全集。`.quality("generated").tokenize(...)` 复用同一个 tokenizer 目录、
`dataset_id` 和 `input_id`，仅通过 `selection_factory` 在读取时投影 accept rows。不同 quality rule
或 label selection 因此不复制 token store，也不重新执行 codec。

#### Tokenizer view

```bash
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh glm4 --device cuda:1
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh longcat --device cuda:2
```

这些 producer 物化当前已存在 `cycle_v3` waveform `sample_id` 的 tokenizer sibling；翻译过滤、
TTS 和 tokenizer 可以交错推进，各自只消费已经发布的 ID。训练侧通过
`speech.quality("generated").tokenize(...)` 投影 speech-quality `accept`，不是通过 tokenizer job 预先删除
reject rows。各 tokenizer 的生产参数和实测建议维护在 [`../../jobs/README.md`](../../jobs/README.md)
与实验结果中，不作为资源 identity 的一部分。

跨 store 的对应关系只使用稳定 `sample_id`。因此过滤结果可以稀疏或重排（例如只含
`1`、`5`），下游会物化这两个 ID；只有调用方显式请求物理 store 中不存在的 `2`、`3`、`4`
时，读取入口才一次报告全部缺失 ID。

#### Legacy lineage

| Lineage | 物理输入 | Engine | 当前用途 |
| --- | --- | --- | --- |
| `cycle_v3` | model-v2 `accept` | vLLM-Omni | 当前生产与消费默认 |
| `cycle_v2` | model-v2 `accept` | PyTorch | 显式 rollback |
| `cycle_v1` | full generated-translation universe | PyTorch | 历史资产读取/复现 |
| `random_v2` | full generated-translation universe | PyTorch | 历史资产读取/复现 |

切换 lineage 会改变 dataset、input、provider identity 和物理 sibling store。任何显式 root 都只
表示标准 store 位置，不能据此推断 lineage。

#### Alternative providers

provider-neutral 入口仍可显式生产 CosyVoice、MOSS 或 Spark。例如 CosyVoice3：

```bash
COSYVOICE_PROMPT_AUDIO=/path/to/seed.wav \
  jobs/wmt19/translation/speech/produce.sh zh-en \
  --reference-id speaker-a-v1 \
  --load-vllm --max-concurrency 4 --device cuda:1
```

这些资源使用各自独立的 provider、dataset 和 store identity，不属于 `cycle_v3`。多设备列表会
启动一张卡一个完整模型 replica；它不是 DDP，也不等同于 vLLM-Omni 单实例内部的
`deploy_config`。

## 原生 WMT19 filter policies

`wmt19.load()` 默认读取 `AnyDataset.preset(Preset.WMT19)` 的 zh-en `train` split，
应用 anydataset 的 `TranslationQuality.from_preset(Preset.WMT19, zh, en)`，并只保留
`accept` label。首次读取没有 ready cache 时，anydataset 会在自己的 cache 下执行过滤；
该规则是纯文本规则，workspace 固定在 CPU 执行。

原始数据默认固定到 Hugging Face dataset revision
`c8a87a86736e7bf10c74c22e9033eba9146774e9`，避免 upstream 更新后静默复用旧 filter
cache。调用方可以在 `raw(...)` 中显式覆盖 revision；固定 filter policy 时必须使用固定
revision。

当前 anydataset preset filter 的默认参数是：

- `review_min_ratio=0.2`
- `review_max_ratio=6.0`
- `reject_min_ratio=0.05`
- `reject_max_ratio=20.0`
- `min_identical_script_chars=4`

规则检查 source/target 文本有效性、字符长度比、跨语言同文、placeholder、HTML tag、
复杂数字和数字值一致性。zh-en 自动使用 anydataset 的双向数字等价层，对全角数字、
范围端点、有限的中英文数量单位、世纪年代和显式月份做严格 multiset 比较；无法证明
等价的表达继续拒绝。它不包含 Bicleaner、TextAcceptability、ChineseGEC 或模型推理。
workspace 默认入口目前只为 zh-en 定义；其他语言对使用 `wmt19.raw(...)` 后显式选择
自己的处理流程。

filter cache identity 使用
`translation_quality_rules_v2`。修改 anydataset 的默认阈值或规则语义时，
必须同步升级该名字，避免复用旧 cache。

### model_v1

`wmt19.Filter.MODEL_V1` 是独立的模型过滤版本，不改变轻量默认。它先只保留默认 filter
的 `accept` 分区，再串联：

1. source 中文 GEC：`shibing624/mengzi-t5-base-chinese-correction`，固定 revision
   `e770b823df9e3ca89759f45685e5ed248236dcfb`，`max_edit_ratio=0.05`。
2. target 英文可接受性：`textattack/roberta-base-CoLA`，固定 revision
   `3ccf3a400f2fa75ff257eac171047603ffbe84f1`，`min_score=0.7`。

两个 Hub snapshot 分别声明为 `zhuyin.models.WMT19_GEC` 和 `WMT19_COLA`。路径查询与
artifact status 是只读的；model worker 首次构造 predicate 时才调用幂等 `ensure()`，原子发布到
`$MODELS_HOME/<artifact>/<revision>`（未配置时使用 `$STATIC_HOME/models`），再把本地 snapshot
路径交给 Transformers。filter rule 的 `content_id` 仍由上述 repo、revision 和推理语义固定，物理
路径不进入 identity。

两条模型规则都通过 batch predicate 执行。GEC reject 后 acceptability accept 会形成
`review`；公开 `model_v1` loader 只保留最终 `accept`。模型、revision、阈值、token 上限和
规则顺序共同进入 filter `content_id`，语义变化不会复用旧 cache。

生产过滤入口：

```bash
jobs/wmt19/filter/model_v1.sh \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 \
  --batch-size 64
```

入口先使用 CPU 多进程准备轻量分区，再让 anydataset 按设备切分 model stage。首次运行会
下载固定模型和 WMT19 parquet；cache、Hugging Face 根和报告位置应由 job 环境或提交命令
显式放到容量足够的 store。

### model_v2

`wmt19.Filter.MODEL_V2` 保留 `model_v1` 和默认 filter 的语义及 cache 不变。它直接从 raw
WMT19 开始，不再先丢弃默认轻量规则的 reject 分区，并按以下顺序分类：

1. 无效或空文本、语言不匹配、长重复、极端长度比、HTML tag 或严格 placeholder 不一致是
   `reject`。
2. 中等长度异常、跨语言同文、脚本异常、控制字符、Unicode 替换字符和归一化后的数字
   multiset 不一致是 `review`，不会被数字格式、年份、货币 surface 或零宽字符直接硬拒绝。
3. 其余 pair 使用 `bitextor/bicleaner-ai-full-en-zh` 双语互译概率模型；名义分界为
   `accept >= 0.45`、`reject < 0.2`，两个分界两侧的 `±0.001` 统一进入 `review`，避免
   batch 浮点漂移改变 cache label。有软异常的高分 pair 仍留在 `review`。

checkpoint 固定到 revision `7bed823cb30402e331d3d653b3898bbc1b38a386`。该模型和
`bicleaner-ai` 使用 GPL-3.0，运行入口要求可选依赖 `bicleaner-ai==3.6` / TensorFlow；普通
`wmt19.load()`、`raw()` 和 `model_v1` 导入不加载这些依赖。每条 metrics 只保存 label、flags、
Bicleaner score 和长度统计，正文通过 metrics index 回查输入 dataset。

BiCleaner snapshot 声明为 `zhuyin.models.WMT19_BICLEANER`。worker 构造 scorer 时先通过相同
artifact 契约确保本地 snapshot，再把目录作为 `model_path` 交给 `BicleanerAIScorer`；repo 和
revision 仍单独保留为语义 identity，本地路径只控制加载且不会触发 scorer 内部的 Hub 下载。

生产与 probe 共用一个入口：

```bash
jobs/wmt19/filter/model_v2.sh \
  --split 'train[:100000]' \
  --devices cuda:0 \
  --batch-size 64 \
  --audit-samples-per-label 32
```

`model_v2` workflow 不构造默认轻量分区。公开 loader 仍只选择 `accept`；`review` 和
`reject` 保留在完整 filter generation 中供审计，不会静默并入训练集。
probe 开启 metrics 后，`--audit-samples-per-label` 会在 reports 目录生成确定性 reservoir
sample，并在 `summary.json` 汇总各 label 的 score histogram、missing score 和 flag 频次。

在线 source producer 使用 `wmt19.decisions(filter=Filter.MODEL_V2)` 按 raw WMT19 的稳定
sample 顺序发布有界 decision window。每次 `produce()` 最多推进下一个缺失 window；consumer
只读取连续 committed prefix 的 `accept` selection。model_v2 的在线 decision 固定保存 metrics，
因此 `review` / `reject` 的 flags 和 Bicleaner score 可由同一 generation 审计，不需要重跑规则。
`model_v1` 依赖默认轻量 `accept` 的两级 chain，不复用这个 raw decision 入口。
