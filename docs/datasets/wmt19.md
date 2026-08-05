# WMT19

原生 WMT19 文本对入口位于 `zhuyin.datasets.wmt19.wmt19`，与准备后的
`wmt19_tts` 物理 store 分开：

```python
from zhuyin.datasets.wmt19 import wmt19

train = wmt19.load()
validation = wmt19.load(split="validation")
model_train = wmt19.load(filter=wmt19.Filter.MODEL_V1)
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

teacher 生成 source/target waveform 并发布标准 store 后，通过独立的
`streaming_s2st.waveform(...).load()` / `streaming_s2st.codec(...).load()` 读取；该资源不会
应用原 `moss_tts` selection，也不会再次展开方向。完整 store 和 codec 契约见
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
复杂数字和数字值一致性。它不包含 Bicleaner、TextAcceptability、ChineseGEC 或模型推理。
默认规则目前只为 zh-en 定义；其他语言对使用 `wmt19.raw(...)` 后显式选择自己的处理流程。

filter cache identity 使用
`wmt19_zh_en_translation_quality_rules_v1`。修改 anydataset 的默认阈值或规则语义时，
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
