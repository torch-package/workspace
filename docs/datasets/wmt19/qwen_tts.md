# WMT19 Qwen TTS

本文覆盖三个互不替代的资源族：

1. generated translation 派生的 Qwen `cycle_v3` paired speech，这是当前训练生产主线；
2. 原生 WMT19 validation 派生的 paired speech；
3. 原生 WMT19 text × speaker 展开的独立 speaker grid。

当前契约以本文、[`../wmt19.md`](../wmt19.md) 和 [`../../../WORKFLOW.md`](../../../WORKFLOW.md)
为准。[`speech_architecture_cleanup.md`](speech_architecture_cleanup.md) 是历史重构记录，不定义当前
lineage 或默认值。

## Current Translation-Speech Mainline

Qwen translation speech 的当前默认 lineage 是逻辑名 `cycle_v3`，物理目录名为 `cycle-v3`。
它读取 generated-translation model-v2 `accept` selection，使用 vLLM-Omni、concurrency 4、pair
batch 4 和 `gpu_memory_utilization=0.45`。生产配置不设置性能 benchmark 使用的
`max_new_tokens` 上限。

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translations

speech = (
    translations()
    .direction(source=Lang.ZH, target=Lang.EN)
    .synthesize("qwen")  # qwen_lineage defaults to cycle_v3
)
waveforms = speech.load()
quality_waveforms = speech.quality("generated").load()
quality_bicodec = speech.quality("generated").tokenize("bicodec").load()
```

完整生产顺序是 translation、translation quality、waveform、speech-quality decisions、tokenizer。
各行表示独立 job；`follow` 和 tokenizer producer 可以在上游增长期间常驻：

```bash
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/qwen_tts/translation_speech.sh zh-en --device cuda:0
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0
```

`follow` 会用通用 `generated` profile 持续发布 speech-quality decision 并生成 follower summary；
`audit --samples N` 用于固定前缀验收，二者都不是只读检查。
`.quality("generated")` 只投影 decision 中的 `accept` rows。
tokenizer producer 物化当前已发布 waveform 的完整 `sample_id` universe；在 selected-input
lineage 下，这个 universe 是上游过滤后的稀疏子集。翻译过滤、TTS 和 tokenizer 可以交错推进，
`.quality("generated").tokenize(...)` 复用同一 tokenizer store，再按稳定 `sample_id` 投影 selection。
显式请求物理 store 中不存在的 ID 时，读取入口会聚合报告所有缺失 ID。

规范自动路径是：

```text
wmt19/machine_translation/qwen3-0.6b/
  model-v2-selection-v1/
  branches/<direction>/text_to_speech/qwen/cycle-v3/
    waveform/<split>
    tokenizer/<codec>/<split>
```

每个方向拥有独立的 committed prefix、producer lock 和恢复状态。多设备列表表示每张卡一个完整
模型 replica；vLLM-Omni `deploy_config` 只负责单个模型实例内部的 stage placement，两者不能
互相推断。

| Lineage | Translation input | Engine | Status |
| --- | --- | --- | --- |
| `cycle_v3` | model-v2 `accept` | vLLM-Omni | current default |
| `cycle_v2` | model-v2 `accept` | PyTorch | explicit rollback |
| `cycle_v1` | full generated-translation universe | PyTorch | historical read/reproduction |
| `random_v2` | full generated-translation universe | PyTorch | historical read/reproduction |

显式 root 只改变物理位置，不选择 lineage。旧 lineage 必须显式传 `qwen_lineage=` 或
`--qwen-lineage`；进程环境不改变 lineage。

Qwen waveform 的 READ binding 对历史 catalog 的 `dataset_id` 名称差异使用显式
`identity_ignore_keys=frozenset({"dataset_id"})`。这只允许已经由 canonical 路径绑定证明的旧
store 被读取；
reader、universe 和 speech-quality decision 仍采用磁盘 catalog 的真实完整 identity/hash，其他
provenance 字段和 schema 继续严格校验。WRITE binding 不忽略任何字段，不能借此向旧 identity
追加数据。

## Speaker Grid

speaker grid 与 translation speech 共享 pinned Qwen/Opus 基础 composition，但输入、row shape、
manifest、dataset identity 和生产 job 都独立。它由以下四层组合：

1. `anydataset.dataset` 为一个或多个 text item 增加 `TextView.SPEAKERS`；
2. `scripts.wmt19.qwen_tts.speaker_grid` 固定 WMT19 rows、speaker 轴和 provider；
3. `scripts.wmt19.qwen_tts.tokenizer` 物化完整 grid 的 tokenizer view；
4. `zhuyin.datasets.wmt19.qwen_speaker_grid()` 读取 waveform 或 tokenizer store。

通用 speaker assignment、flat grid 和 `SpeechGridView` 属于 `anydataset`；workspace 只持有 WMT19
具体资源与 manifest 契约。

正式入口使用 typed `status` / `produce` 子命令。默认物化 source/target 两个 role 与
vivian/ryan 两个 speaker；source sample id、role、speaker 和 pinned provider 一起进入 identity：

```bash
python -m scripts.wmt19.qwen_tts.speaker_grid status
python -m scripts.wmt19.qwen_tts.speaker_grid produce --device cuda:0
```

物理 store 使用 anydataset 的 text-major flat speaker grid 契约；每条 flat sample 的 text meta
保存 `TextMeta.SOURCE_INDEX` 和 `TextMeta.LANG`。这样 materializer 的 resume、sharding、
失败重跑和质量过滤仍按单条 waveform 处理，同时 loader 不需要为旧 store 做隐式兼容。

WMT19 speaker-grid prepare 入口写入默认语言：source 为 `Lang.ZH`，target 为 `Lang.EN`。
workspace loader 只校验物理 store 中的 `TextMeta.LANG` 已存在且属于调用方允许的语言集合，
不再根据 manifest role 现场补语言。

可读取的逻辑 grid 还必须有同目录的 `speaker_grid_manifest.jsonl`。正式入口写入 source
`sample_id`，并用 summary 中的 digest 检查两份 sidecar 是否属于同一次发布。

旧版 speaker-grid store 如果已经生成但缺少 `TextMeta.LANG`，使用 manifest-only 迁移补齐；
该脚本只重写 `samples.parquet`，不解码或重写 payload shards：

```bash
PYTHONPATH=src:../third_party/anydataset/src \
python -m scripts.wmt19.qwen_tts.migrate_speaker_grid_lang /data/qwen_tts_speaker_grid
```

正式修改前可先加 `--dry-run` 查看待更新数量。迁移使用 AnyDataset 事务化 metadata patch；
如果已有错误语言值，脚本默认报错，确认要按 manifest 覆盖时再显式传 `--overwrite`。waveform、LongCat 和
BiCodec store 是独立物理 store，需要分别迁移。

正式 WMT19/Qwen 入口默认把 Qwen 输出编码为 Ogg/Opus，并作为 `AudioView.FILE` 存入
anydataset store，避免把 float waveform 直接写盘。`speaker_grid()` 会在 cell 读取时
透明解码并恢复标准 `AudioView.WAVEFORM`，所以训练和 grid API 不需要区分物理格式；tokenizer
物化也通过同一 flat cells 读取。编码固定为 48 kHz、64 kbps、VBR on；Opus
编解码依赖 `soundfile>=0.13.1`。

WMT19 speaker-grid prepare 入口和正式 job 拥有 source selection、样本范围、speaker 集合、
音频格式和并行参数。WMT19 源数据过滤发生在生成侧：默认 `--source-filter default`，直接使用
原生 WMT19 的公开 filter policy；需要审计完整 raw source 时显式传 `--raw-source`。本文只依赖最终输出
是带 `speaker_grid_manifest.jsonl` 的 flat audio store；运行默认和 benchmark 分别以
`jobs/wmt19/qwen_tts/speaker_grid/waveform.sh` 与 [`docs/fdu-remote.md`](../../fdu-remote.md) 为准。

默认 variant 和 manifest 文件名由内部 WMT19 Qwen resource contract 统一持有。显式 `root`
表示一个标准 store；没有显式 root 时，waveform 使用
`datasets_home()/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000`，tokenizer 使用对应的
`speaker_grid/tokenizer/<name>/train_0_10000`。Fudan 的大 store 实体通过规范逻辑入口下的
文件系统软链接接入；loader、script 和 job 不设置数据集专用 root 环境变量，也不直接依赖物理盘。

`train_0_10000` 是已发布 v1 store 的读取默认，用于保持现有 waveform、
BiCodec 和 LongCat 资产可读。新的正式生产 job 不覆写该路径；waveform 与派生 tokenizer/BPE
CLI 通过 `published_speaker_grid_variant()` 派生
`train_0_10000_v2_<digest>`，digest 覆盖 source filter、role、speaker、provider 和
output contract。waveform 与派生 tokenizer/BPE job 共用这个 v2 variant，避免新配置
与 v1 或另一个 v2 发布共用物理目录。只有 v2 资产通过验收并显式更新
loader default 后，普通 `speaker_grid()` 读取才会切换。

### Grid Loader

物化 store 的物理样本仍是 flat audio cell。对 WMT19 默认设置来说，10,000 条
source sample × 2 个 text row（role metadata 为 source/target）× 2 个 speaker
会物化为 40,000 条 flat audio；这不是
20,000 条二维数据。workspace 公开 loader 是 `zhuyin.datasets.wmt19.qwen_speaker_grid()`；
只有 Qwen-TTS 支持 speaker list，因此这里暴露的是 WMT19 语义 grid view。公开调用顺序是
`qwen_speaker_grid(...).load()`：

- `qwen_speaker_grid(tokenizer=None).load()`：waveform view，shape 是 `source × text × speaker`。
- `qwen_speaker_grid(tokenizer=...).load()`：tokenizer view，同样是 `source × text × speaker`。

普通 WMT19 MOSS waveform/token 数据使用公开的 source-owned 链
`WMT19().synthesize("moss").tokenize(...)`，不暴露 speaker grid。历史
`$STATIC_HOME/datasets/wmt19_tts` prepared waveform/text/codec loader 和 workflow 已删除；
Qwen prepare 直接读取原生 WMT19 text source。

Qwen grid loader 读取已经物化好的 generated grid，不复用 WMT19 source filter。
`qwen_speaker_grid(...).filter(None)` 是 no-op；非空 revision 读取 canonical waveform store
发布的 immutable source-level selection artifact。artifact 记录固定打开视图的 AnyDataset
`universe_id()`、每个 source rectangle 的稳定 cell `sample_id()` lineage、有序
`(sample_id, AudioMeta.DURATION)` 摘要，以及 `speaker_grid_manifest.jsonl` checksum；不读取或
哈希 AnyDataset 的物理 Parquet 布局。选择后仍保留每个 source 的完整 `text × speaker` 矩形。
tokenizer 只能作为 `provenance.input_id` 指向该 waveform universe 的直接子视图接收 artifact，
并按 sample lineage 投影；revision 缺失、duration 或 lineage 不完整、parent identity 错误、grid
manifest 漂移都会明确失败。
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

selection artifact 只允许从 canonical waveform store 发布；使用 `--attach-to TOKENIZER ROOT`
可在完整校验 parent、duration、lineage 和 grid manifest 后，将 artifact 以临时目录加原子 rename
复制到 tokenizer store，不创建依赖源路径的 symlink。例如追加
`--attach-to bicodec /data/qwen-grid-bicodec`。训练侧再通过
`qwen_speaker_grid(...).filter("max_duration_v1").load()` 使用；不要把训练的 token/frame
cost budget（例如 4800）当作 duration 秒阈值。

WMT19 Qwen 数据以 source sample 作为公开 item 轴；每次读取一个 source 时返回
`text × speaker` 的二维 block，source/target 只是 text slot 上的 role 标签：

```python
from anydataset.types import Role
from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid

grid = qwen_speaker_grid(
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
jobs/qwen_tts/speaker_grid/smoke.sh
```

### Tokenizer Views

tokenizer 是同一逻辑 speaker grid 的另一个 audio view，不是独立 fixed-speaker dataset。物化入口
遍历完整 flat grid，不接受 source、text 或 speaker 过滤；输出 store 复制并校验同一份
`speaker_grid_manifest.jsonl`：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19.qwen_tts.tokenizer \
  produce \
  --tokenizer bicodec \
  --input-root /data/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000 \
  --output-root /data/wmt19/qwen_tts/speaker_grid/tokenizer/bicodec/train_0_10000
```

同一参数把 `produce` 换成 `status` 即可只读检查 coverage 和 provenance，不加载 tokenizer。
`produce` 默认设备为 `auto`；DAC/LongCat 默认 batch 1，BiCodec/GLM4 默认 batch 8。input/output root
必须是非嵌套的独立 store。workflow 在写入前固定 source grid manifest contract，完成后校验
store 与原 manifest 一致；不完整 staging 缺少 recovery contract 或 ready store 指向不同 source
都会明确失败。

正式 LongCat、BiCodec、DAC 和 GLM4 job 使用同一入口：

```text
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
jobs/wmt19/qwen_tts/speaker_grid/dac.sh
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/glm4.sh
```

waveform 和 tokenizer 都使用同一个 source × text × speaker grid：

```python
from typing import cast

from anydataset.types import AudioItem, AudioView, Modality, Role
from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid

wav_grid = qwen_speaker_grid(root="/data/qwen-grid").load()
token_grid = qwen_speaker_grid(
    tokenizer=SpeakerGridTokenizer.BICODEC,
    root="/data/qwen-grid-bicodec",
).load()

wav = wav_grid.select(source=0, text=Role.SOURCE, speaker="vivian").load()
waveforms = wav.waveforms
sample_rate = wav.sample_rate

# Tokenizer grids preserve the same manifest order but expose token payloads as cells.
token_source = token_grid.source(0)
text_position = token_grid.text_roles.index(Role.SOURCE)
speaker_position = token_grid.speaker_ids.index("vivian")
cell_position = text_position * len(token_grid.speaker_ids) + speaker_position
token_sample = token_source.cells[cell_position]
token_audio = cast(AudioItem, token_sample[Role.DEFAULT, Modality.AUDIO])
codes = token_audio.tokenizer_codes(AudioView.BICODEC)
semantic = codes["semantic"]
global_codes = codes["global"]
```

`select(...).load()` 是 waveform grid 的 padded structured selection；tokenizer grid 不把 frame
codes 伪装成 waveform，因此 tokenizer consumer 直接遍历 manifest-validated `grid.cells`，并用
`AudioItem.tokenizer_codes(...)` 读取对应 codec contract。

LongCat 每个 cell 保留 canonical `semantic` / `acoustic` frame-code payload；BiCodec 每个 cell
保留独立的 `semantic` / `global` payload，固定 global unit 不广播到 semantic frame；DAC 每个
cell 保留 `[frame, 9]` 的 `rvq_0...rvq_8` frame-code tensor。需要完整
source/target 或同 speaker 配对时，训练采样器按 `grid.row_specs`、`grid.speaker_ids` 和
manifest-validated flat cell 顺序组合，不再维护第二套 paired dataset。

旧 grid 如果仍使用 `{"semantic", "acoustic"}`，先运行
`python -m scripts.anydataset_store.bicodec_global OLD_ROOT NEW_ROOT` 写出新 store。
迁移会复制并校验 speaker-grid manifest，但不会复制绑定旧 snapshot 的 `.selections`；新 root
需要重新发布 grid revision。

BiCodec BPE 在 tokenizer view 物化之后单独训练，只读取每个 flat cell 的
`AudioView.BICODEC["semantic"]`。`global` 保持原始 32-slot structured IDs，既不进入
BPE corpus，也不写回 anydataset store：

```bash
python -m scripts.wmt19.qwen_tts.bpe status
python -m scripts.wmt19.qwen_tts.bpe train
python -m scripts.wmt19.qwen_tts.bpe evaluate --report /tmp/bicodec-bpe-eval.json
```

默认 artifact 位于
`$AUDIO_BPE_HOME/bicodec/semantic/vocab_100k_minfreq_0_maxlen_none_codes_8192/`
（未设置 `AUDIO_BPE_HOME` 时使用 `$STATIC_HOME/bpe`），包含 `codec_bpe.json`、
`meta.json` 和 `eval.json`。旧 `BPE_CACHE_DIR` 不再作为 fallback，单独设置时会明确要求迁移。
`meta.json` 绑定 state format、相对路径、字节数和 SHA-256；state 在发布后被截断、替换或修改时，
`Artifact.load()` 会在调用 AnyTrain loader 前明确失败。
`--cell-limit` 选择 manifest 顺序的确定前缀，并进入 artifact path/source contract；source、trainer、
tokenizer、stream、codebook 或实际 vocabulary 任一不匹配都会在加载前失败。`train` 通过 sibling
staging 原子发布，已有目录只允许严格验证后复用，不执行覆盖或删除。训练/解析顺序是 raw
semantic IDs → semantic BPE → BiCodec stream packing；外层 structured grammar 仍是
`bicodec-v1`。

## Native Validation Speech

训练链的 Qwen translation-speech 以 generated translation 为文本输入；validation 则直接使用
WMT19 自带的 3,981 条 `zh/en` pair：

```bash
jobs/wmt19/qwen_tts/source_validation_speech.sh --device cuda:0
```

该 job 调用 `scripts.wmt19.qwen_tts.source_speech`，固定 `split=validation`、Vivian/Ryan cycle
assignment 和当前 vLLM-Omni paired provider。每条 pair 的 source/target 共享 speaker，物理输出为
一条包含两个 role 的 Opus sample；它不读取 `translations()`、model-v2 translation decisions 或
translation-speech branch。规范输出是：

```text
$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation
```

读路径通过 `WMT19(split="validation").synthesize("qwen").load()` 解码为 waveform；tokenizer
siblings 使用 `text_to_speech/qwen/cycle-v3/tokenizer/<codec>/validation`，继续保持相同 paired
sample identity。自定义 speaker 集合会改变 input identity，必须同时使用隔离的显式 `root`，
不能写入规范 validation store。

## Operational Boundaries

本文只记录 Qwen TTS 的数据契约、公开入口和当前 lineage。复旦远程操作、具体 host/GPU、
大 store 路径、batch/worker benchmark、监控命令和长跑注意事项统一维护在
[`../../fdu-remote.md`](../../fdu-remote.md)，资产当前状态维护在
[`../../fdu-assets.md`](../../fdu-assets.md)，避免同一批运行事实在多个文档里分叉。

这些运行记录属于 workspace 的 WMT19/Qwen-TTS runbook，不属于 anydataset 的通用 API。只有
materializer 的批量 OOM fallback、resume 和 worker 语义本身才适合下沉到
`third_party/anydataset` 文档。
