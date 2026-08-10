# Qwen TTS Speech

Qwen TTS speech 由四层独立能力组合：

1. `anydataset.dataset` 给任意 map-style canonical dataset 的一个或多个 text item 增加
   `TextView.SPEAKERS`。
2. `scripts.wmt19.qwen_tts.speech` 选择参与 TTS 的 text references，并使用
   `QwenTTSProvider` 和 `ModalityMaterializer` 生成同 role audio。
3. `scripts.wmt19.qwen_tts.tokenizer` 从 prepared waveform store 物化完整 grid 的
   tokenizer audio view。
4. `zhuyin.datasets.wmt19.qwen_tts` 用同一个 grid 接口读取 waveform 或 tokenizer store。

通用 speaker 条件、assignment、flat speaker grid、`SpeakerAudioGrid` 选择和
`AudioView.SPEAKERS` / `AudioView.SPEAKER_LENGTHS` 契约属于 `anydataset`，见
[`third_party/anydataset/docs/design.md`](../../../third_party/anydataset/docs/design.md#speaker-条件)。

## Qwen Materialization

普通 Qwen TTS 物化可以同时选择多个 text references。例如同时为 WMT19 source/target
text 指定 speaker：

```python
from anydataset.dataset import SpeakerAssignment
from anydataset.types import Modality, Role
from scripts.wmt19.qwen_tts.speech import materialize_qwen_tts_speech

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

需要为每条 text 生成完整 speaker 集合时，使用 Qwen speaker-grid Cartesian workflow：

```python
from scripts.wmt19.qwen_tts.speech import materialize_qwen_tts_speaker_grid

materialize_qwen_tts_speaker_grid(
    text_dataset_factory=text_dataset_factory,
    speaker_ids=("vivian", "ryan"),
    output_dir="/data/qwen_tts_speaker_grid",
    split="train",
    audio_format="opus",
)
```

物理 store 使用 anydataset 的 text-major flat speaker grid 契约；每条 flat sample 的 text meta
保存 `TextMeta.SOURCE_INDEX` 和 `TextMeta.LANG`。这样 materializer 的 resume、sharding、
失败重跑和质量过滤仍按单条 waveform 处理，同时 loader 不需要为旧 store 做隐式兼容。

WMT19 speaker-grid prepare 入口写入默认语言：source 为 `Lang.ZH`，target 为 `Lang.EN`。
workspace loader 只校验物理 store 中的 `TextMeta.LANG` 已存在且属于调用方允许的语言集合，
不再根据 manifest role 现场补语言。

`materialize_qwen_tts_speaker_grid()` 只负责物化 audio store；可读取的逻辑 grid 还必须有
同目录的 `speaker_grid_manifest.jsonl`。WMT19 speaker-grid prepare 入口和 standalone smoke
入口都会写这份 manifest。

旧版 speaker-grid store 如果已经生成但缺少 `TextMeta.LANG`，使用 manifest-only 迁移补齐；
该脚本只重写 `samples.parquet`，不解码或重写 payload shards：

```bash
PYTHONPATH=src:../third_party/anydataset/src \
python -m scripts.wmt19.qwen_tts.migrate_speaker_grid_lang /data/qwen_tts_speaker_grid
```

正式修改前可先加 `--dry-run` 查看待更新数量；默认会备份
`samples.parquet` 到 `samples.before-text-lang.parquet`。如果已有错误语言值，脚本默认报错，
确认要按 `speaker_grid_manifest.jsonl` 覆盖时再显式传 `--overwrite`。waveform、LongCat 和
BiCodec store 是独立物理 store，需要分别迁移。

正式 WMT19/Qwen 入口默认把 Qwen 输出编码为 Ogg/Opus，并作为 `AudioView.FILE` 存入
anydataset store，避免把 float waveform 直接写盘。`speaker_grid()` 会在 cell 读取时
透明解码并恢复标准 `AudioView.WAVEFORM`，所以训练和 grid API 不需要区分物理格式；tokenizer
物化也通过同一 flat cells 读取。默认压缩级别 0.8 在现有 Qwen 样本上约为 58 kbps；Opus
编解码依赖 `soundfile>=0.13.1`。

WMT19 speaker-grid prepare 入口和正式 job 拥有 source selection、样本范围、speaker 集合、
音频格式和并行参数。WMT19 源数据过滤发生在生成侧：默认 `--source-filter default`，直接使用
原生 WMT19 的公开 filter policy；需要审计完整 raw source 时显式传 `--raw-source`。本文只依赖最终输出
是带 `speaker_grid_manifest.jsonl` 的 flat audio store；运行默认和 benchmark 分别以
`jobs/wmt19/qwen_tts/speaker_grid/base.sh` 与 [`docs/fdu-remote.md`](../fdu-remote.md) 为准。

路径、env 名、默认 variant 和 manifest 文件名由内部 contract
`zhuyin.datasets.wmt19.qwen_tts` 统一持有。解析优先使用各 view 的
`QWEN_TTS_SPEAKER_GRID*_ROOT`；没有显式 root 时，使用
`$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/speaker_grid/waveform*/train_0_10000`，再回退到
`datasets_home()`。Fudan 的 `jobs/env.sh` 默认把 `QWEN_TTS_DATASETS_HOME` 设为
`/mnt/pami201/zhuyin/datasets`；其他 location 默认使用 `$STATIC_HOME/datasets`。

## Fudan Production Notes

本文只记录 Qwen TTS grid 的数据契约和 loader 边界。复旦远程操作、具体 host/GPU 选择、
大 store 路径、batch/worker benchmark、监控命令和长跑注意事项统一维护在
[`docs/fdu-remote.md`](../fdu-remote.md)，避免同一批实验结论在多个文档里分叉。

这些记录属于 workspace 的 WMT19/Qwen-TTS runbook，不属于 anydataset 的通用 API。只有
materializer 的批量 OOM fallback、resume 和 worker 语义本身才适合未来下沉到
`third_party/anydataset` 文档。

## Grid Loader

物化 store 的物理样本仍是 flat audio cell。对 WMT19 默认设置来说，10,000 条
source sample × 2 个 text row（role metadata 为 source/target）× 2 个 speaker
会物化为 40,000 条 flat audio；这不是
20,000 条二维数据。workspace 公开 loader 位于 `zhuyin.datasets.wmt19.qwen_tts`；
只有 Qwen-TTS 支持 speaker list，因此这里暴露的是 WMT19 语义 grid view。公开调用顺序是
`resource.view(...).load()`：

- `qwen_tts.speaker_grid(tokenizer=None).load()`：waveform view，shape 是 `source × text × speaker`。
- `qwen_tts.speaker_grid(tokenizer=...).load()`：tokenizer view，同样是 `source × text × speaker`。

普通 WMT19 MOSS waveform/token 数据使用公开的 source-owned 链
`WMT19().synthesize("moss").tokenize(...)`，不暴露 speaker grid。历史
`$STATIC_HOME/datasets/wmt19_tts` prepared waveform/text/codec loader 和 workflow 已删除；
Qwen prepare 直接读取原生 WMT19 text source。

Qwen grid loader 读取已经物化好的 generated grid，不复用 WMT19 source filter。
`qwen_tts.speaker_grid(...).filter(None)` 是 no-op；非空 revision 读取该物理 waveform 或
tokenizer store 自己的 immutable source-level selection artifact。artifact 同时绑定 anydataset
store snapshot 和 `speaker_grid_manifest.jsonl` checksum，选择后仍保留每个 source 的完整
`text × speaker` 矩形。revision 缺失、store 被改写或 grid manifest 漂移都会明确失败。
需要控制哪些 WMT19 source 进入 Qwen 生成时，仍使用 prepare 入口的
`--source-filter` / `--raw-source`；这和生成后的 grid quality revision 是两套独立契约。

默认 duration 过滤 workflow 只扫描 sample manifest 的 `AudioMeta.DURATION` cost row，不读取
waveform/tokenizer payload。阈值必须显式以秒配置；任一必需 cell 超阈值时拒绝整个 source，并把
counts、异常 flat cell、role、speaker 和 duration 写入 artifact 的 checksum-bound
`audit.json`：

```bash
PYTHONPATH=src:../third_party/anydataset/src \
python -m scripts.wmt19.qwen_tts.speaker_grid_selection \
  --root /data/qwen-grid \
  --revision max_duration_v1 \
  --max-duration-seconds "$MAX_DURATION_SECONDS"
```

tokenizer store 是独立物理 snapshot，需要对对应 tokenizer root 单独发布 revision，例如增加
`--tokenizer bicodec --root /data/qwen-grid-bicodec`。训练侧再通过
`qwen_tts.speaker_grid(...).filter("max_duration_v1").load()` 使用；不要把训练的 token/frame
cost budget（例如 4800）当作 duration 秒阈值。

WMT19 Qwen 数据以 source sample 作为公开 item 轴；每次读取一个 source 时返回
`text × speaker` 的二维 block，source/target 只是 text slot 上的 role 标签：

```python
from anydataset.types import Role
from zhuyin.datasets.wmt19 import qwen_tts

grid = qwen_tts.speaker_grid(
    root="/data/qwen_tts_speaker_grid",
).load()
assert grid.shape == (10_000, 2, 2)
assert len(grid) == 10_000
assert grid.text_roles == (Role.SOURCE, Role.TARGET)

block = grid[0]
assert block.shape == (2, 2)

cell = grid.select(source=0, text=Role.SOURCE, speaker="vivian").load()
```

`select(source=..., text=..., speaker=...)` 会读取一个 source sample 内的 text × speaker
矩形，可选收窄到单个 text slot 或 speaker。`text` 可以是 slot 下标，也可以是
`Role.SOURCE` / `Role.TARGET` 这样的 text role 标签。workspace loader 根据
`speaker_grid_manifest.jsonl` 恢复 WMT19 source/target row 的 role、source index 和语言；
role 只是 text row metadata，不作为独立 public axis。

loader 必须在 store root 读取 `speaker_grid_manifest.jsonl`。manifest 每条记录严格包含
`flat_index`、`source_index`、`role` 和 `speaker_id`；第一组相同 `(source_index, role)`
记录定义 speaker 轴，后续每个 `(source_index, role)` 物理 row 必须完整复现相同 speaker 顺序。manifest entry
数量必须与物理 store 相同，row key 不得重复。source index、text speaker view、已存在的
audio speaker meta、采样率或 waveform shape 不匹配时 loader 明确报错，不静默重排或重标。

内部物理 flat 顺序为：

```text
flat_index=0, source_index=0, role=source, speaker=vivian
flat_index=1, source_index=0, role=source, speaker=ryan
flat_index=2, source_index=0, role=target, speaker=vivian
flat_index=3, source_index=0, role=target, speaker=ryan
```

这个折叠布局只作为 store/resume/materializer 实现细节保留；公开 API 暴露
`source × text × speaker`，因此 dataloader 应按 source 迭代 10,000 次，每次得到
`text × speaker` block。需要遍历底层物理 cell 的 workflow 使用 `grid.cells`，
并保持输出仍由 manifest 校验。

Smoke 入口会生成 2 条文本 × 2 个 speaker，写入 default-role manifest，并导出 grouped wav：

```text
jobs/wmt19/qwen_tts/speaker_grid/smoke.sh
```

## Tokenizer Views

tokenizer 是同一逻辑 speaker grid 的另一个 audio view，不是独立 fixed-speaker dataset。物化入口
遍历完整 flat grid，不接受 source、text 或 speaker 过滤；输出 store 复制并校验同一份
`speaker_grid_manifest.jsonl`：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19.qwen_tts.tokenizer \
  --tokenizer bicodec \
  --input-root /data/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000 \
  --output-root /data/wmt19/qwen_tts/speaker_grid/tokenizer/bicodec/train_0_10000
```

正式 LongCat、BiCodec 和 GLM4 job 使用同一入口：

```text
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/glm4.sh
```

waveform 和 tokenizer 都使用同一个 source × text × speaker grid：

```python
from anydataset.types import AudioView, Role
from zhuyin.datasets.wmt19 import qwen_tts

wav_grid = qwen_tts.speaker_grid(root="/data/qwen-grid").load()
token_grid = qwen_tts.speaker_grid(
    tokenizer=qwen_tts.Tokenizer.BICODEC,
    root="/data/qwen-grid-bicodec",
).load()

wav = wav_grid.select(source=0, text=Role.SOURCE, speaker="vivian").load(
    view=AudioView.WAVEFORM,
)
tokens = token_grid.select(source=0, text=Role.SOURCE, speaker="vivian").load(
    view=AudioView.BICODEC,
)

waveforms, sample_rate = wav.audio.views[AudioView.WAVEFORM]
semantic = tokens.audio.views[AudioView.BICODEC]["semantic"]
global_codes = tokens.audio.views[AudioView.BICODEC]["global"]
assert wav.text_indices == tokens.text_indices
assert wav.source_indices == tokens.source_indices
assert wav.roles == tokens.roles
assert wav.texts == tokens.texts
```

LongCat selection block 是 `[selected_text, speaker, frame, codebook]` Tensor。
如果需要完整 source/target 配对 tensor，可以按 `grid.source_indices` / `grid.text_roles` 在训练采样器中
组合。BiCodec tokenizer view 保留独立的 `semantic` 和 `global`
`[selected_text, speaker, unit, codebook]` Tensor；固定 global unit 不广播
到 semantic frame。需要“同 speaker、不同 text”时直接取 column block，再由训练采样器在
text 轴选择 target/reference，不再维护第二套 paired dataset。

旧 grid 如果仍使用 `{"semantic", "acoustic"}`，先运行
`python -m scripts.anydataset_store.bicodec_global OLD_ROOT NEW_ROOT` 写出新 store。
迁移会复制并校验 speaker-grid manifest，但不会复制绑定旧 snapshot 的 `.selections`；新 root
需要重新发布 grid revision。

BiCodec BPE 在 tokenizer view 物化之后单独训练，只读取每个 flat cell 的
`AudioView.BICODEC["semantic"]`。`global` 保持原始 32-slot structured IDs，既不进入
BPE corpus，也不写回 anydataset store：

```bash
jobs/wmt19_tts/bpe/bicodec.sh
```

默认 artifact 位于
`$BPE_CACHE_DIR/bicodec/semantic/vocab_100k_minfreq_0_maxlen_none_codes_8192/`
（未设置 `BPE_CACHE_DIR` 时使用 `$STATIC_HOME/bpe`），包含 `codec_bpe.json`、
`meta.json` 和 `eval.json`。训练/解析顺序是 raw semantic IDs → semantic BPE →
BiCodec stream packing；外层 structured grammar 仍是 `bicodec-v1`。
