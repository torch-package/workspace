# Qwen TTS Speech

Qwen TTS speech 由四层独立能力组合：

1. `anydataset.dataset` 给任意 map-style canonical dataset 的一个或多个 text item 增加
   `TextView.SPEAKERS`。
2. `scripts._qwen_tts_speech` 选择参与 TTS 的 text references，并使用
   `QwenTTSProvider` 和 `ModalityMaterializer` 生成同 role audio。
3. `scripts/prepare_qwen_tts_codec_view.py` 从 prepared waveform store 物化完整 grid 的
   codec audio view。
4. `zhuyin.datasets.qwen_tts_speech` 用同一个 grid 接口读取 waveform 或 codec store。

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
    audio_format="opus",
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

WMT19 source/target 的语言不重复写入物理 speaker store。workspace loader 根据 manifest role
在逻辑 cell 上恢复 `TextMeta.LANG`；默认 source 为 `Lang.ZH`、target 为 `Lang.EN`，也可通过
`source_lang` / `target_lang` 显式覆盖。物理 store 已存在但与 manifest role 冲突的语言会明确失败。

`materialize_qwen_tts_speaker_grid()` 只负责物化 audio store；可读取的逻辑 grid 还必须有
同目录的 `role_speaker_manifest.jsonl`。WMT19 role-speaker prepare 入口和 standalone smoke
入口都会写这份 manifest。

正式 WMT19/Qwen 入口默认把 Qwen 输出编码为 Ogg/Opus，并作为 `AudioView.FILE` 存入
anydataset store，避免把 float waveform 直接写盘。`qwen_tts_speaker_grid()` 会在 cell 读取时
透明解码并恢复标准 `AudioView.WAVEFORM`，所以训练和 grid API 不需要区分物理格式；codec
物化也通过同一 flat cells 读取。默认压缩级别 0.8 在现有 Qwen 样本上约为 58 kbps；Opus
编解码依赖 `soundfile>=0.13.1`。

默认规模是 10,000 条 WMT19 样本，source/target × vivian/ryan 后得到 40,000 条 flat audio。
默认并行参数为 batch size 8、4 个读取 worker、prefetch 2、4 个写 worker 和写 prefetch 8；
显存不足时优先降低 batch size，CPU 或 NAS 压力过大时再降低 worker。

路径解析优先使用各 view 的 `WMT19_QWEN_TTS_ROLE_SPEAKER*_ROOT`；没有显式 root 时，
使用 `$WMT19_QWEN_TTS_DATASETS_HOME/wmt19_qwen_tts_role_speaker*/train_0_10000`，再回退到
`datasets_home()`。复旦 job 在 `jobs/env.sh` 中把前者默认设为 `$STATIC_HOME/datasets`。

## Grid Loader

prepared grid 通过 workspace loader 暴露为 `text × speaker` 二维逻辑对象：

```python
from anydataset.types import Role
from zhuyin.datasets.qwen_tts_speech import qwen_tts_speaker_grid

grid = qwen_tts_speaker_grid(
    root="/data/qwen_tts_speaker_grid",
)
assert grid.shape == (2, 2)

row = grid.select(text=0).load()
column = grid.select(speaker="vivian").load()
whole = grid.select().load()
cell = grid.select(text=0, speaker="vivian").load()
```

`select()` 只记录选择，不读取 audio view；`load(view=...)` 才读取并 padding 被选中的矩形。
当选中 cells 只有一个可合并的 audio view 时可以省略 `view`，多个 view 时必须显式指定。返回的
`SpeakerAudioBlock` 不压缩长度为 1 的轴：

- `text_indices` 和 `texts` 描述 text 轴。
- `source_indices` 保存原始 dataset index；WMT19 source/target row 共享同一个值。
- `roles` 保存每个 text row 的 `Role`。
- source/target row 的 text meta 带有 loader 恢复的 `TextMeta.LANG`；default-role row 不推断语言。
- `speaker_ids` 描述 speaker 轴。
- `audio` 是标准 `AudioItem`，实际 payload 从本次选择的 `audio.views[view]` 读取。
- `lengths` 是 `[text, speaker]`，保存当前 view padding 前的主 unit 长度。
- waveform block 继续提供 `waveforms` 和 `sample_rate` 便捷属性。

因此行、列、整体和 cell 的前两维分别是 `[1, S]`、`[N, 1]`、`[N, S]` 和
`[1, 1]`。`grid.select().load(view=...)` 会一次把整个网格读入内存，只适合规模允许的调用。

训练和逐条读取仍使用 map-style 视图：`grid.rows` 按 text 聚合，`grid.cells` 保留物理
text-major flat store。为保持原有调用方式，`len(grid)` 和 `grid[index]` 分别委托给
`grid.rows` 的长度和单行读取。按 text 聚合后的 sample：

- text item 保留原文和 `TextMeta.SOURCE_INDEX`，移除单条 flat sample 的 speaker view。
- `AudioView.WAVEFORM` 仍是 `(waveform_tensor, sample_rate)`，speaker 是 tensor 第 0 维。
- `AudioView.SPEAKERS` 定义 speaker 轴顺序。
- `AudioView.SPEAKER_LENGTHS` 保存当前选择 view 在 padding 前的真实长度。
- grouped audio 不再使用单值语义的 `AudioMeta.SPEAKER_ID`；speaker 轴只由
  `AudioView.SPEAKERS` 表达。

loader 必须在 store root 读取 `role_speaker_manifest.jsonl`。manifest 每条记录严格包含
`flat_index`、`source_index`、`role` 和 `speaker_id`；第一组相同 `(source_index, role)`
记录定义 speaker 轴，后续每个 text row 必须完整复现相同 speaker 顺序。manifest entry
数量必须与物理 store 相同，row key 不得重复。source index、text speaker view、已存在的
audio speaker meta、采样率或 waveform shape 不匹配时 loader 明确报错，不静默重排或重标。

WMT19 默认 flat 顺序因此恢复为：

```text
text_index=0, source_index=0, role=source
text_index=1, source_index=0, role=target
text_index=2, source_index=1, role=source
text_index=3, source_index=1, role=target
```

同一 speaker 的 column block 对应：

```python
block = grid.select(speaker="vivian").load()
assert block.text_indices == (0, 1, 2, 3)
assert block.source_indices == (0, 0, 1, 1)
assert block.roles == (Role.SOURCE, Role.TARGET, Role.SOURCE, Role.TARGET)
```

Smoke 入口会生成 2 条文本 × 2 个 speaker，写入 default-role manifest，并导出 grouped wav：

```text
jobs/qwen_tts/speaker_grid/smoke.sh
```

## Codec Views

codec 是同一逻辑 speaker grid 的另一个 audio view，不是独立 fixed-speaker dataset。物化入口
遍历完整 flat grid，不接受 role、speaker 或 text limit 过滤；输出 store 复制并校验同一份
`role_speaker_manifest.jsonl`：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python scripts/prepare_qwen_tts_codec_view.py \
  --codec bicodec \
  --input-root /data/wmt19_qwen_tts_role_speaker/train_0_10000 \
  --output-root /data/wmt19_qwen_tts_role_speaker_bicodec/train_0_10000
```

正式 LongCat 和 BiCodec job 使用同一入口：

```text
jobs/wmt19_tts/qwen_role_speaker/bicodec.sh
jobs/wmt19_tts/qwen_role_speaker/longcat.sh
```

waveform 和 codec loader 都返回 `SpeakerAudioGrid`：

```python
from anydataset.types import AudioView
from zhuyin.datasets.qwen_tts_speech import (
    QwenCodec,
    qwen_tts_speaker_codec_grid,
    qwen_tts_speaker_grid,
)

wav_grid = qwen_tts_speaker_grid(root="/data/qwen-grid")
codec_grid = qwen_tts_speaker_codec_grid(
    codec=QwenCodec.BICODEC,
    root="/data/qwen-grid-bicodec",
)

wav = wav_grid.select(speaker="vivian").load(view=AudioView.WAVEFORM)
codec = codec_grid.select(speaker="vivian").load(view=AudioView.BICODEC)

waveforms, sample_rate = wav.audio.views[AudioView.WAVEFORM]
semantic = codec.audio.views[AudioView.BICODEC]["semantic"]
acoustic = codec.audio.views[AudioView.BICODEC]["acoustic"]
assert wav.text_indices == codec.text_indices
assert wav.source_indices == codec.source_indices
assert wav.roles == codec.roles
assert wav.texts == codec.texts
```

LongCat view 是 `[text, speaker, frame, codebook]` Tensor。BiCodec view 保留独立的
`semantic` 和 `acoustic` `[text, speaker, unit, codebook]` Tensor；固定 acoustic unit 不广播
到 semantic frame。需要“同 speaker、不同 text”时直接取 column block，再由训练采样器在
text 轴选择 target/reference，不再维护第二套 paired dataset。
