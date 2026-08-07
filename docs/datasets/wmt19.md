# WMT19

## 动态派生视图

新代码可以从原生 WMT19 资源直接构造不可变链，而不是先选择一个脱离 source 的物理
store：

```python
from zhuyin.datasets.wmt19 import WMT19

speech = (
    WMT19()
    .filter(text_rule)
    .synthesize("moss", device="cuda:0")
    .filter(speech_rule)
)
tokens = speech.tokenize("longcat")
selected_tokens = tokens.filter(token_rule)

with selected_tokens.load(device="cuda:0") as dataset:
    sample = dataset[0]
```

这里的 transform 和 selection 是两层契约：

- WMT 文本 filter 会扫描完整原生 WMT19 universe。
- MOSS 为完整 WMT19 universe 生成 source/target 两个 waveform；source filter 不减少生成量。
- speech filter 会扫描完整 MOSS waveform universe。
- LongCat 会处理完整 waveform universe 中 source/target 两个 audio role；两个 filter 都不减少
  tokenization 量。
- token filter 同样扫描完整 token universe，只在最终返回边界追加 selection；它不改变 token
  store、status 或 finalize 身份。
- 最终返回的 `dataset` 才按绑定顺序应用所有 selection 的交集；一对一阶段始终保留稳定
  `sample_id`。

首次访问如果没有兼容的 ready store，会在线计算当前样本，并在后台继续覆盖完整 universe，
同时把结果异步写入 staging。返回对象必须用 context manager 或显式 `close()`；成功关闭会等待
完整 coverage 和 staging flush，但不会自动发布 canonical store。生产发布显式分阶段执行：

```python
speech.finalize(devices="cuda:0,cuda:1", batch_size=1)
tokens.finalize(devices="cuda:0,cuda:1", batch_size=8)
```

大规模 WMT19 推荐先完成 waveform canonical store，再多卡 finalize token view。直接
`speech.tokenize(...).load()` 允许两个阶段同时在线，适合调试和小规模访问；它会同时持有 MOSS
与 tokenizer runtime，显存规划由调用方负责。当前 AnyDataset 不把 incomplete staging 暴露成
可读 dataset；如果下游再次请求一个已经 staged、但尚未 canonical publish 的 waveform，在线
source 会重新计算该值。因此昂贵的完整生产链应按上面的 waveform -> token 顺序发布，而不是
依赖未发布 staging 充当随机读 cache。

默认物理布局把 `moss_tts` 当作资源族、view 当作独立目录、split 当作 canonical leaf：

```text
$STATIC_HOME/datasets/wmt19/moss_tts/waveform/train
$STATIC_HOME/datasets/wmt19/moss_tts/longcat/train

$DYNAMIC_HOME/anydataset/materialize/wmt19/moss_tts/waveform/train
$DYNAMIC_HOME/anydataset/materialize/wmt19/moss_tts/longcat/train
```

不能让 waveform canonical store 本身再包含 `longcat` 子 store：AnyDataset 发布 canonical root
时需要原子替换该目录，这样组织会让两个 store 互相覆盖。因此这里没有含糊的 `base`，而是
明确使用 `waveform` 与 tokenizer 名作为 sibling view。`synthesize(root=...)` 的 `root` 是
`moss_tts` 资源族目录；`tokenize(root=...)` 仍表示该 token view 的精确 canonical store。

filter 不进入 transform path、MOSS provider identity 或 LongCat provider identity，因此改变
source/speech selection 不会复制 waveform/token store。MOSS `provider_id` 只描述 AnyTrain
backend、生成参数和 paired-source-reference adapter；LongCat 复用与 Common Voice 相同的全局
AnyTrain tokenizer descriptor。WMT token view 使用可静态推导的显式 `input_id`：它由 pinned
WMT source `Spec.id`、MOSS provider semantic identity 和 paired-waveform recipe contract 组成，
不需要打开 WMT 数据，也不受 selection、物理 root 或执行 device 影响。waveform/token store
都显式使用逻辑 split 作为 `dataset_id`，所以 exact custom root 的 basename 不会改变 universe
identity。

MOSS 默认模型固定为 `OpenMOSS-Team/MOSS-TTS-v1.5` revision
`cdd3b911b1585e3f2dbc7775ef10f9926f58850a`，audio tokenizer 固定为
`OpenMOSS-Team/MOSS-Audio-Tokenizer` revision
`3cd226ba2947efa357ef453bcad111b6eafba782`。远程 codec source 在构造 provider 时先解析到该
snapshot，再把本地 snapshot 路径交给 AnyTrain；显式 `codec_model_path` 则按调用方声明直接
使用。model/codec revision、dtype 和 attention implementation 进入 `provider_id`；设备、cache
目录和本地物理路径不进入。

动态入口的 split 同时是 canonical store leaf，只接受单个相对 Hugging Face split expression。
`train[:100]` 这类 slice 合法；绝对路径、`.`、`..`、正反斜杠路径会直接拒绝。

历史 `$STATIC_HOME/datasets/wmt19_tts/{base,longcat,...}` prepared store 不再提供公开
dataset 入口，只由 workspace 私有 adapter、历史 `streaming_s2st` 兼容路径和
`scripts/wmt19_tts/` archival workflow 维护。历史 `longcat` 是完整 frame tensor 契约；新的
`.tokenize("longcat")` 是 AnyTrain native semantic/acoustic mapping，二者不会静默复用物理
slot，也不会互相 fallback。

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

需要把每个平行文本对作为两个独立 teacher-translation seed 时，使用单独的高层入口：

```python
from zhuyin.datasets.wmt19 import translation_seed

seeds = translation_seed.load()
assert len(seeds) == 2 * len(wmt19.load())
```

`translation_seed.load()` 先按原 WMT19 pair 执行 filter，再把第 `i` 个 pair 展开为两个稳定
index：`2*i` 是原 source -> target language，`2*i+1` 是原 target -> source language。每个展开
sample 的 source text 是待翻译 seed；target text item 只保留目标语言和原 WMT19 global index，
不会暴露原平行语料另一侧的文本。翻译 provider 必须生成新的 target text，materializer 因而会
把两个方向作为两个独立 sample 写入 store，而不是把原 pair 直接当作监督标签。

需要做生成质量审计时，可显式调用 `seeds.reference_translation(index)` 取得该方向对应的原
WMT19 对侧文本。这个诊断入口独立于 `__getitem__`：reference 不会随 seed sample 进入 store、
collate 或训练标签；合成 producer 应把它写入独立 sidecar，再与模型生成的 target text 对比。

teacher 生成 source/target waveform 并发布标准 store 后，通过独立的
`streaming_s2st.waveform(...).load()` / `streaming_s2st.codec(...).load()` 读取；该资源不会
应用历史 prepared-store selection，也不会再次展开方向。完整 store 和 codec 契约见
[`streaming_s2st.md`](streaming_s2st.md)。

`wmt19.load()` 默认读取 `AnyDataset.preset(Preset.WMT19)` 的 zh-en `train` split，
应用 anydataset 的 `TranslationQuality.from_preset(Preset.WMT19, zh, en)`，并只保留
`accept` label。首次读取没有 ready cache 时，anydataset 会在自己的 cache 下执行过滤；
该规则是纯文本规则，workspace 固定在 CPU 执行。

原始数据默认固定到 Hugging Face dataset revision
`c8a87a86736e7bf10c74c22e9033eba9146774e9`，避免 upstream 更新后静默复用旧 filter
cache。调用方可以在 `raw(...)` 中显式覆盖 revision；发布 filter policy 时必须使用固定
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

## model_v1

`wmt19.Filter.MODEL_V1` 是独立的模型过滤版本，不改变轻量默认。它先只保留默认 filter
的 `accept` 分区，再串联：

1. source 中文 GEC：`shibing624/mengzi-t5-base-chinese-correction`，固定 revision
   `e770b823df9e3ca89759f45685e5ed248236dcfb`，`max_edit_ratio=0.05`。
2. target 英文可接受性：`textattack/roberta-base-CoLA`，固定 revision
   `3ccf3a400f2fa75ff257eac171047603ffbe84f1`，`min_score=0.7`。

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

## model_v2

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
