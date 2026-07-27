# Qwen TTS Speech

Qwen TTS speech 由四层独立能力组合：

1. `anydataset.dataset` 给任意 map-style canonical dataset 的一个或多个 text item 增加
   `TextView.SPEAKERS`。
2. `scripts._qwen_tts_speech` 选择参与 TTS 的 text references，并使用
   `QwenTTSProvider` 和 `ModalityMaterializer` 生成同 role audio。
3. `scripts/prepare_qwen_fixed_speaker_codec.py` 从 prepared waveform store 物化
   backend-native semantic/acoustic units。
4. `zhuyin.datasets.qwen_tts_speech` 读取 prepared speaker-grid 和 fixed-speaker codec store。

## Speaker View

`TextView.SPEAKERS` 是独立的生成条件 view。单条 sample 中它是一个 speaker id 字符串，
不放进 text meta，也不依赖 Qwen。生成后的 audio item 使用
`AudioMeta.SPEAKER_ID` 记录实际 speaker。

普通 assignment 不改变数据集长度，并支持多个 text references。例如同时为 WMT19
source/target text 指定 speaker：

```python
from anydataset.dataset import SpeakerAssignment
from anydataset.types import Modality, Role
from scripts._qwen_tts_speech import materialize_qwen_tts_speech

materialize_qwen_tts_speech(
    text_dataset_factory=text_dataset_factory,
    assignments={
        (Role.SOURCE, Modality.TEXT): SpeakerAssignment(
            ("vivian", "ryan"),
            mode="cycle",
        ),
        (Role.TARGET, Modality.TEXT): SpeakerAssignment(
            ("ryan",),
            mode="cycle",
        ),
    },
    output_dir="/data/qwen_tts",
)
```

workflow 会先把输入 sample 投影到 assignments 中显式列出的 text references，因此原数据集
中其他 audio/image/text item 不会被 `ModalityMaterializer` 误判为本次 TTS 输入。未列出的
text reference 不生成 audio。

## Speaker Grid

需要为每条 text 生成完整 speaker 集合时，使用单 reference Cartesian workflow：

```python
from scripts._qwen_tts_speech import materialize_qwen_tts_speaker_grid

materialize_qwen_tts_speaker_grid(
    text_dataset_factory=text_dataset_factory,
    speaker_ids=("vivian", "ryan"),
    output_dir="/data/qwen_tts_speaker_grid",
    split="train",
)
```

物理 store 顺序为：

```text
text_index=0, speaker=vivian
text_index=0, speaker=ryan
text_index=1, speaker=vivian
text_index=1, speaker=ryan
```

每条 flat sample 的 text meta 保存 `TextMeta.SOURCE_INDEX`。这样 materializer 的 resume、
sharding、失败重跑和质量过滤仍按单条 waveform 处理。

## Grid Loader

prepared grid 通过 workspace loader 暴露为 `text × speaker` 二维逻辑对象：

```python
from zhuyin.datasets.qwen_tts_speech import qwen_tts_speaker_grid

grid = qwen_tts_speaker_grid(
    root="/data/qwen_tts_speaker_grid",
    speaker_ids=("vivian", "ryan"),
)
assert grid.shape == (2, 2)

row = grid.select(text=0).load()
column = grid.select(speaker="vivian").load()
whole = grid.select().load()
cell = grid.select(text=0, speaker="vivian").load()
```

`select()` 只记录选择，不读取 waveform；`load()` 才读取并 padding 被选中的矩形。返回的
`SpeakerAudioBlock` 不压缩长度为 1 的轴：

- `text_indices` 和 `texts` 描述 text 轴。
- `speaker_ids` 描述 speaker 轴。
- `waveforms` 是 `[text, speaker, channel, time]`。
- `lengths` 是 `[text, speaker]`，保存 padding 前的真实长度。
- `sample_rate` 是选中 waveform 共享的采样率。

因此行、列、整体和 cell 的前两维分别是 `[1, S]`、`[N, 1]`、`[N, S]` 和
`[1, 1]`。`grid.select().load()` 会一次把整个网格读入内存，只适合规模允许的调用。

训练和逐条读取仍使用 map-style 视图：`grid.rows` 按 text 聚合，`grid.cells` 保留物理
text-major flat store。为保持原有调用方式，`len(grid)` 和 `grid[index]` 分别委托给
`grid.rows` 的长度和单行读取。按 text 聚合后的 sample：

- text item 保留原文和 `TextMeta.SOURCE_INDEX`，移除单条 flat sample 的 speaker view。
- `AudioView.WAVEFORM` 仍是 `(waveform_tensor, sample_rate)`，speaker 是 tensor 第 0 维。
- `AudioView.SPEAKERS` 定义 speaker 轴顺序。
- `AudioView.SPEAKER_LENGTHS` 保存每个 waveform 在 padding 前的真实长度。
- grouped audio 不再使用单值语义的 `AudioMeta.SPEAKER_ID`；speaker 轴只由
  `AudioView.SPEAKERS` 表达。

speaker id 必须唯一，且顺序是物理 store 契约的一部分。读取时必须传入生成时的相同顺序；
source index、text speaker view、已存在的 audio speaker meta、采样率或 waveform shape
不匹配时 loader 明确报错，不静默重排或重标。

Smoke 入口会生成 2 条文本 × 2 个 speaker，并导出 grouped wav：

```text
jobs/qwen_tts/speaker_grid/smoke.sh
```

## Fixed-Speaker Codec Store

需要训练显式区分 semantic/acoustic units 的模型时，先从 role-speaker waveform store 选择
一个 role 和 speaker，再物化 codec store。`--codec` 只接受 anytrain registry 中声明
`SEMANTIC_ACOUSTIC` capability 的 backend；当前包括 BiCodec 和 LongCat：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python scripts/prepare_qwen_fixed_speaker_codec.py \
  --codec bicodec \
  --input-root /data/wmt19_qwen_tts_role_speaker/train_0_1000 \
  --output-root /data/qwen_fixed_speaker_codec \
  --role target \
  --speaker-id vivian
```

正式 BiCodec job 使用同一入口：

```text
jobs/wmt19_tts/qwen_role_speaker/bicodec.sh
```

产物按 `<root>/<codec>/<split>/` 组织，包含 `manifest.json`、`samples.pt` 和 `_READY`。
loader 返回严格的 sample 对象，并通过 `codes` 恢复 anytrain 的 `SemanticAcousticCodes`：

```python
from zhuyin.datasets.qwen_tts_speech import qwen_fixed_speaker_codec

dataset = qwen_fixed_speaker_codec(
    codec="bicodec",
    root="/data/qwen_fixed_speaker_codec",
)
semantic = dataset[0].codes.semantic
acoustic = dataset[0].codes.acoustic
```

两个 unit tensor 分别保持 `[unit, codebook]`；BiCodec 的固定 acoustic slot 不广播到
semantic frame，也不伪装成 `AudioView.BICODEC` 的 frame/codebook 轴。旧的 per-sample
sidecar format 和 `wmt19_tts_codec(codec=Codec.BICODEC)` loader 不再支持。

需要同 speaker、不同文本的 acoustic reference 时，使用 paired loader：

```python
from zhuyin.datasets.qwen_tts_speech import qwen_fixed_speaker_codec_pairs

dataset = qwen_fixed_speaker_codec_pairs(
    codec="bicodec",
    root="/data/qwen_fixed_speaker_codec",
)
sample = dataset[0]
target = sample.target
reference = sample.reference
```

`QwenFixedSpeakerCodecPairSample` 保留 target/reference 在 source store 中的 index，以及两边完整的
`QwenFixedSpeakerCodecSample`，因此 utterance id、speaker、text 和 codec units 不会在配对时丢失。
对每个 target，dataset 按 source 顺序选择下一个 speaker 相同、utterance id 不同且文本不同的
reference，必要时从末尾环回。配对结果只由 prepared store 顺序决定，不依赖 DataLoader batch 或
shuffle；任一 target 找不到合法 reference 时，构造 loader 立即报错。
