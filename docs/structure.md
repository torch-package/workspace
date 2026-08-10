# Workspace Structure

`workspace` 把机器 profile、物理路径和已处理资产包装成稳定的逻辑对象。调用方只依赖
公开入口的参数和返回对象，不依赖机器目录、第三方缓存布局或脚本中间产物。

## Target Layout

```text
src/zhuyin/
  env.py                         # 机器 profile、workspace root 和临时环境上下文
  audio_tokenizers.py            # 已发布 audio tokenizer artifact 的公共加载入口
  _audio_tokenizers.py           # 公共 loader 与 observer 共用的无加载路径解析
  _locations/
    fudan.py                     # 复旦机器默认 homes 和 marker
    hz.py                        # 杭州 no-implement 占位；启用时单独补 profile 和测试
    us.py                        # US no-implement 占位；启用时单独补 profile 和测试
  datasets/
    common_voice.py              # Common Voice source/filter/tokenizer 链式入口
    covost2.py                    # 自动下载的 canonical S2TT 验证入口
    libritts.py                   # 自动下载的 canonical TTS 验证入口
    online.py                    # 廉价在线 reject-replace 安全网与 duration predicate
    wmt19/wmt19.py               # 原生 WMT19 资源、过滤策略和动态链起点
    wmt19/translation.py         # WMT19 双向机器翻译资源
    wmt19/translation_speech.py  # generated translation 的双向 Qwen waveform 资源
    wmt19/synthesis.py           # source-owned MOSS waveform 派生视图
    wmt19/translation_seed.py    # WMT19 pair 展开为双向 teacher-translation seed
    wmt19/qwen_tts.py            # prepared Qwen speaker-grid 按 text 聚合读取
  tokenizers/
    _codec_bpe_artifact.py       # BPE 训练默认值和 artifact 命名
    codec_bpe.py                 # tokenizer artifact 定位与加载
scripts/
  assets/
    observe.py                   # 逐项访问所有公开资产 loader 并输出结构化状态
  common_voice/
    tokenizer_view.py            # Common Voice tokenizer status/produce 入口
  wmt19_tts/
    dynamic_view.py              # WMT19 MOSS/LongCat 在线视图性能 probe
    io.py                        # store 状态和报告 IO
    telemetry.py                 # WMT19 filter GPU telemetry
  qwen_tts/
    speaker_grid.py              # 独立 Qwen TTS speaker-grid smoke 入口
    wmt19_speaker_grid.py        # WMT19 text × Qwen speaker-grid 物化入口
    tokenizer.py                 # Qwen speaker-grid LongCat/BiCodec/GLM4 视图
    speech.py                    # 多 text-ref speaker assignment 与 Qwen TTS 物化 workflow
  anydataset_store/
    audio_duration.py            # anydataset store audio duration metadata 迁移
    longcat_view.py              # 通用 anydataset prepared audio store LongCat 视图
jobs/
  env.sh                         # 共享 runtime 环境解析：LOCATION、Python、cache、resource 默认值
  location.sh                    # 按 marker 自动推断 location，优先级 us > hz > fudan
  common_voice/tokenizer/*.sh    # Common Voice tokenizer 物化任务
  wmt19_tts/dynamic/*.sh         # WMT19 source-owned 动态视图 probe
  wmt19/qwen_tts/speaker_grid/*.sh # speaker-grid base store 及其派生表示
  qwen_tts/speaker_grid/*.sh     # 独立 Qwen TTS speaker-grid 任务
docs/
  datasets/                      # 公开数据集契约
  dev-env.md                     # 开发环境、共享 /mnt env 和 cache 约定
  fdu-remote.md                  # 复旦远程 job、存储和 GPU 调参 runbook
  structure.md                   # workspace 总体边界和迁移顺序
```

同一个公开导入路径只能有一种物理实现。`zhuyin.env` 使用单文件 `env.py`，不同时保留
`env.py` 和 `env/` 包。公开模块最多到第二级，不在 `zhuyin` 或 `zhuyin.datasets`
聚合导出具体入口。

## Public Contracts

### Environment

`zhuyin.env` 是机器相关公开信息的唯一所有者，并从私有
`src/zhuyin/_locations/fudan.py` 读取当前已实现 location 的本地配置，包括：

- `Location.FUDAN` 的 location-wide `STATIC_HOME`、`DYNAMIC_HOME` 默认值。
- `filter_cache_roots()` 的 location-owned filter cache 发现根；第一项是
  `ANYDATASET_HOME` 对应的规范根，后续项只用于观察历史 generation。
- Fudan 自动探测所需的文件系统 marker。
- `context()`、`location()`、`static_home()`、`dynamic_home()`、`datasets_home()` 和
  `filter_cache_roots()`。

其他 location 只在 `_locations/` 保留 no-implement 占位文件，并保留公开 location 名称；
它们不提供默认 home、marker 或数据源。需要启用时在同一改动里补齐 profile、loader source 和测试。

数据集 export、模型 checkpoint 等具体资产路径不属于 `zhuyin.env`；它们由对应 loader 或
资源模块根据 workspace root 解析。

Fudan 的默认 home 和代码 checkout 都应位于共享 `/mnt` 树下，允许使用 pami201/pami202
这类共享挂载前缀；不要落到单台服务器本地 home。当前代码默认放在 `$DYNAMIC_HOME/repos/workspace`。
`HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE`、`ANYTRAIN_HOME` 和 `TORCH_HOME` 属于
runtime/cache 环境，由 `jobs/env.sh` 按 `$WORKSPACE_ENV_HOME` 统一派生，默认跟随
`$DYNAMIC_HOME/envs/$WORKSPACE_CONDA_ENV`，不在具体 job wrapper 中重复定义。
共享 `/mnt` 环境默认只按 Python 和 CUDA runtime 分类，明确依赖冲突时才增加用途后缀；
完整约定见 [`docs/dev-env.md`](dev-env.md)。

环境函数按以下顺序纯解析路径：

1. 当前进程环境变量。
2. `LOCATION=fudan` 对应的默认值；使用默认 home 时发 `RuntimeWarning`。

`location()` 读取 `$LOCATION`，缺失时根据 marker 探测；多个 marker 同时满足时按
`us > hz > fudan` 选择。当前只有 Fudan 提供 marker 和默认 homes，因此自动探测实际只会落到 Fudan。
`static_home()`、`dynamic_home()`、`datasets_home()` 和 `filter_cache_roots()` 返回解析结果但不修改
`os.environ`。公开 loader 直接调用这些纯函数获得默认路径，不通过临时环境注入完成普通路径计算。
`filter_cache_roots()` 不改变 AnyDataset 的单一写入根；当显式 `ANYDATASET_HOME` 不等于 location
默认主根时，只返回该显式根，避免把其他 location 的历史 cache 混入当前进程。

`context()` 只临时修改 `LOCATION`、`STATIC_HOME`、`DYNAMIC_HOME` 和调用方显式传入的
额外变量，退出时恢复现场。显式 override、当前环境和 location 默认值使用同一套纯解析
逻辑。`context()` 只用于确实要求环境变量的第三方代码或脚本，不是 loader 解析路径的
必要前置。它不自动派生 `HF_HOME`、`BPE_CACHE_DIR`、`TORCH_HOME` 或模型专用路径。

### Dataset Loaders

公开 loader 返回稳定逻辑对象，并隐藏机器专用协议和 export 路径。默认参数必须能够构造
目标对象；缺少文件、请求的视图没有可用物理来源或参数组合无效时直接抛出清晰异常。

Common Voice 不公开机器 profile，并通过不可变资源对象表达 source、过滤和 tokenizer
之间的对齐关系：

```python
from zhuyin.datasets.common_voice import CommonVoice

source = CommonVoice(root=None, split="train")
dataset = source.load()
tokens = source.filter(audio_rule).tokenize("longcat").filter(token_rule)
```

`CommonVoice.root` 只选择 raw source；`.tokenize(..., root=...)` 的 `root` 是精确的 canonical
token store。过滤始终扫描当前阶段的完整 universe，只在最终返回边界应用 selection；tokenizer
物化不因上游或下游过滤而裁剪。完整契约见
[`docs/datasets/common_voice.md`](datasets/common_voice.md)。

CoVoST 2 和 LibriTTS 是相互独立的在线验证入口，分别观察 S2TT 与 TTS；当前 S2ST 主训练
数据由 WMT19 generated-translation speech 资源提供：

```python
from zhuyin.datasets import covost2, libritts

covost2.load()  # zh-CN -> en, validation
libritts.load()  # dev-clean
```

两者都返回惰性 `AnyDataset`。首次访问时由 anydataset 的 Hugging Face source 自动下载 pinned
Parquet+audio 分发并写入 `$ANYDATASET_HOME` source cache；repo、物理 config 和 cache 路径不进入
公开参数。CoVoST 2 返回 source audio/source transcript/target translation，LibriTTS 返回 default
audio/normalized text。完整契约见 [`covost2.md`](datasets/covost2.md) 和
[`libritts.md`](datasets/libritts.md)。

原生 WMT19 文本入口直接组合 anydataset preset 和默认 zh-en translation quality：

```python
from zhuyin.datasets.wmt19 import translation_seed, wmt19

wmt19.load(split="train")  # 默认过滤，只保留 accept
wmt19.load(split="train", filter=wmt19.Filter.MODEL_V1)  # 独立模型过滤版本
wmt19.load(split="train", filter=wmt19.Filter.MODEL_V2)  # raw + 双语质量过滤
wmt19.raw(split="train")   # 完整 preset
translation_seed.load(split="train")  # 每个 filtered pair 展开为两个生成 seed
```

默认 filter 是 anydataset 的 `TranslationQuality.from_preset(Preset.WMT19, zh, en)`，
不包含模型规则；`Filter.MODEL_V1` 在轻量 accept 分区上增加 pinned 中文 GEC 和英文
CoLA batch 规则。其他语言对只通过 `raw(...)` 暴露。完整契约见
[`docs/datasets/wmt19.md`](datasets/wmt19.md)。

`Filter.MODEL_V2` 不复用轻量 accept 分区；它从 raw pair 开始，用保守硬规则、软 review
路由和固定 Bicleaner zh-en checkpoint 生成新的三分区 cache。公开 loader 只选 accept，
模型依赖保持可选并在 worker 内延迟加载。

`translation_seed.load()` 是面向合成/蒸馏流程的高层 wrapper：它在 filter 后将每个 WMT19
pair 展开为正反两个独立 sample，只保留 seed 文本和目标语言，不把原另一侧文本暴露为 target
label。展开后的 map-style 长度严格为原数据集两倍，适合 materializer 以独立 sample index
持久化两个方向。

新 WMT19 waveform/token 视图统一从原生 source-owned 资源派生，不再暴露脱离 source 的
prepared MOSS-TTS dataset 入口：

```python
from zhuyin.datasets.wmt19 import WMT19

source = WMT19(split="train")
speech_all = source.synthesize("moss")
text_rule.bind(dataset_factory=source.load).produce(device="cpu")
speech_all.produce(device="cuda:0")
speech_rule.bind(dataset_factory=speech_all.load).produce(device="cpu")
speech = source.filter(text_rule).synthesize("moss").filter(speech_rule)
tokens = speech.tokenize("longcat")
tokens.produce(device="cuda:0")
token_rule.bind(dataset_factory=speech_all.tokenize("longcat").load).produce()
dataset = tokens.filter(token_rule).load()
```

`synthesize(root=...)` 的 `root` 表示 `wmt19/moss_tts` 资源族目录；waveform 与 tokenizer
canonical store 是其下互不覆盖的 sibling view。过滤只绑定最终 selection，不改变完整 universe
的合成、tokenization 或 provider identity。历史 `$STATIC_HOME/datasets/wmt19_tts/{base,longcat,...}`
loader、selection 和 workflow 已删除；新动态链不会搜索、迁移或 fallback 到这些目录。

双向 Qwen translation speech 直接从 WMT19 翻译资源派生：

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translation_speech_dataset, translations
from zhuyin.datasets.wmt19.translation import translation
from zhuyin.datasets.wmt19.translation_speech import translation_speech

zh_en = translations().language(Lang.EN).synthesize()
zh_en.produce(device="cuda:0")
fixed_branch = zh_en.load()

# Atomic read entrances used by source-owned asset registration.
translation(split="train", source="zh", target="en").load()
translation_speech(split="train", source="zh", target="en").load()

# Training-facing fixed prefix over zh-en and en-zh.
training_data = translation_speech_dataset().load()
```

每个方向拥有独立的 committed waveform prefix、producer lock 和恢复状态。训练 factory 合并
两个 fixed prefix，保留方向前缀的 sample identity；codec token 不在 workspace 物化，而由训练
进程在目标设备上从 waveform 在线编码。完整契约见
[`docs/datasets/wmt19.md`](datasets/wmt19.md)。

Qwen TTS speaker-grid loader 读取已经按 flat cell 展开的物理 store，
并返回 source × text × speaker 的逻辑对象；WMT19 source/target 是每个 source
sample 内 text 轴上的 role 标签：

    qwen_tts.speaker_grid(root=..., split="train").load()
    qwen_tts.speaker_grid(tokenizer=..., root=..., split="train").load()

loader 从 store root 的 `speaker_grid_manifest.jsonl` 读取并校验 speaker 顺序、原始
source index 和 role，不接受调用方重复传入 speaker ids。返回的 `SpeakerGrid`
保留 WMT19 source/target 的逻辑语言 metadata（默认 `zh/en`，可由 loader 参数覆盖），
通过 `grid.select(source=..., text=..., speaker=...)` 选择一个 source、可选 text slot
和可选 speaker；选择本身是惰性的，调用 `load(view=...)` 后才读取并 padding 对应区域。
waveform 和 tokenizer view 返回相同 grid 类型，差异只在可读取的 `AudioItem.views`。

通用 speaker assignment 属于 `anydataset.dataset`；Qwen 物化组合位于
`scripts.wmt19.qwen_tts.speech`。完整契约见
[docs/datasets/wmt19/qwen_tts.md](datasets/wmt19/qwen_tts.md)。

### Tokenizer Artifacts

普通调用方只通过顶层公共入口选择 audio tokenizer 和 BPE 参数：

```python
from zhuyin import audio_tokenizers

tokenizer = audio_tokenizers.bpe("longcat")
```

`audio_tokenizers.bpe()` 的默认参数选择已发布的 `100k` LongCat BPE；`vocab_size`、
`min_frequency`、`max_token_length`、`codebook_sizes` 和 `sample_limit` 可以显式选择其他
已物化配置。它内部通过 `codec_bpe_path()` 定位 artifact，再由 `codec_bpe(path)` 加载对象。
底层 root 按以下顺序解析：

1. 显式 `root`。
2. `$BPE_CACHE_DIR`。
3. `static_home() / "bpe"`。

`codec_bpe()` 只加载公共入口解析出的准确 artifact 路径，不再次解释参数或环境变量；
`codec_bpe_path()` 和 artifact 命名属于内部实现，不作为普通调用方入口。

资产树把 tokenizer 的模态和配置分层表达为
`audio_tokenizers/longcat/bpe/<parameter-name>`。`bpe` 可以注册多个
`CodecBPEConfig`；最后一级仅由 vocab、frequency、token length、codebook 和 sample limit
参数生成。目前发布的 vocab 配置包括 `100k`、`10k` 和 `1k`，所有配置共用
`zhuyin.audio_tokenizers.bpe("longcat")` 入口。

## Script Workflows

### Asset Observer

跨资源资产检查使用 `AssetRegistry` 维护逻辑资产树：一个节点可以同时注册自身 loader probe
并挂接派生 view。独立物化资源在公开原子 read entrance 上使用 `zhuyin.assets.asset` 装饰器声明
family 和完整参数 variant；observer 导入 read module 后自动取得注册实例。组合链和
training convenience factory 不注册额外资产。观察入口不扫描函数名，也不进入
`zhuyin.env.context()` 修改当前环境。`datasets/wmt19/qwen_tts` 自身表示 waveform，tokenizer
view 直接从公开 loader 的枚举展开为下一层；已经删除 loader 的历史 prepared stores 不进入
资产清单：

```bash
python -m scripts.assets.observe
python -m scripts.assets.observe --level sample --only datasets/wmt19/qwen_tts/longcat
python -m scripts.assets.observe --only audio_tokenizers/longcat/bpe
python -m scripts.assets.observe --strict
```

默认 `--level open` 会解析路径、调用 loader，并读取 dataset length、speaker-grid shape 或
tokenizer metadata；`resolve` 只检查入口、路径解析及路径存在性，`sample` 额外读取一个有界
样本并只输出结构信息（字段、view、type、length，以及 tensor dtype、shape、device），不展开
文本、音频或 tensor 内容。每个资产单独捕获并报告 `empty`、`missing`、`unsupported` 或
`error`，所以一个入口失败不会阻断后续入口。
原子 materialization 另外发布结构化 `parameters`、`completed_samples`、
`expected_samples`、`sealed` 和数据状态：零提交且未 sealed 为 `empty`，存在 committed prefix
且未 sealed 为 `generating`，sealed 为 `completed`。该状态不推断 producer 进程是否存活。
`--strict` 会在完整 JSON 输出后，因任意资产未 ready 而返回非零状态。动态 MOSS/LongCat
链的生命周期和性能检查使用 `scripts.wmt19_tts.dynamic_view`。

需要读取真实样本的前端不复用普通结构摘要，而是调用一个资产自己定义的独立
`AssetBrowser`。browser 只通过精确资产路径按需执行；通用 API 和 CLI 是：

```python
preview(asset: str, selection: Mapping[str, str] | None = None) -> dict[str, object]
```

```bash
python -m scripts.assets.observe preview datasets/common_voice \
  --select language=en --select split=train --select sample_index=0
python -m scripts.assets.observe preview datasets/wmt19 \
  --select split=train --select sample_index=0
python -m scripts.assets.observe preview datasets/wmt19/qwen_tts/longcat \
  --select split=train --select source_index=0 \
  --select text_role=source --select speaker_id=vivian
```

schema version 1 的 preview report 包含 `asset`、`entry`、`status`、`phase`、`view`、
`selection`、`missing` 和 `preview`。`view.selectors` 用 `choice` 或 `integer` 描述通用
key/value 选择；required selection 未齐时 `preview` 是 `null`，不会读取样本。完整选择只读取
一个 sample：音频返回带上限的 base64 WAV `media` 和扁平 `fields`；结构视图只返回精确 key
path、type，以及 tensor 的 shape、dtype 和 device。Common Voice 按 language、split、sample index
选择并解码 `AudioView.FILE`；原生 WMT19 默认使用有界的 `train[:64]`，并按 split、sample index
展示 source/target 文本 pair，
不运行任何 filter；Qwen-TTS 按 split、source index、text role、speaker 选择原始 grid cell。
LongCat 保留 `semantic`、`acoustic` 的各自 shape，BiCodec 保留 `semantic`、`global`。
普通 `observe()` 从不调用 browser，也从不包含 WAV bytes 或其他样本 payload；它只带有
`preview_supported` capability marker，供上层在用户点击后延迟请求 descriptor。

Common Voice tokenizer 的覆盖度查询和完整物化统一通过
`python -m scripts.common_voice.tokenizer_view status|produce longcat`。脚本直接构造
`CommonVoice(...).tokenize("longcat")`，不另设函数式 source 或 tokenizer 兼容入口。

WMT19 speech 的普通构造和物化直接使用 `WMT19().synthesize(...).tokenize(...)`；
`scripts.wmt19_tts` 只保留动态链性能 probe 及其轻量 IO/telemetry helper。历史 prepared-store
prepare、codec、filter 和 BPE workflow 不再保留。

脚本层可以依赖 `anydataset` 和 `anytrain` 的公开接口，也可以依赖 `src` 的公开入口来拿到
具体逻辑对象。脚本目录尽量与 `src/zhuyin/datasets/` 的资源族对称：WMT19 动态 probe 放在
`scripts.wmt19_tts`，Qwen TTS speaker-grid 相关 workflow 放在 `scripts.wmt19.qwen_tts`。

无法对应单一 `src` 资源族的跨资源 store 维护、schema/metadata 迁移和兼容修补逻辑，统一放在
`scripts.anydataset_store`。资源族入口不内嵌这类兼容分支；需要修补旧 store 时显式运行对应
维护模块，让数据迁移和正常构建路径分开。

公开脚本入口负责：

1. 定义该入口独有的 argparse 参数。
2. 把参数转换成 scripts 私有 workflow/helper 的严格类型参数。
3. 调用 workflow 并打印或写出顶层 summary。

重复的 store ready 检查、manifest 读取和 JSON/JSONL IO 放在 `scripts.wmt19_tts.io`。业务规则
不放进 IO helper。新增结构优先使用 `TypedDict`、普通不可变值或简单 callable class；需要
新增 dataclass 时按仓库约定先确认。

## Jobs

job wrapper 按逻辑对象、处理阶段和运行变体组织，例如
`jobs/wmt19_tts/dynamic/moss_longcat_probe.sh`。每个路径层级只表达当前位置缺失的信息，不重复父目录，
也不镜像 `scripts/` 的完整实现名称。wrapper 从自身路径定位并 source 根
`jobs/env.sh`，进入项目根目录，只调用一个真实 Python 模块；命令末尾保留 `"$@"`。
location profile 只定义路径 prefix 和 marker；共享 Python 环境、cache 和 workspace-owned
资源默认值由 `jobs/env.sh` 持有。GPU 选择和训练 launcher 属于具体 job wrapper，不写进统一
`scripts/`。

Common Voice LongCat tokenizer 使用
`jobs/common_voice/tokenizer/longcat.sh`，并调用唯一真实入口
`scripts.common_voice.tokenizer_view produce longcat`。

WMT19 动态 probe 的 `--root` 表示隔离的 `wmt19/moss_tts` 资源族目录；不接受旧
`wmt19_tts/base` prepared-store root。

## Migration Order

迁移按公开契约向内推进，每一步完成后都应恢复完整测试收集：

1. 合并 `zhuyin.env` 实现，确保公开导入只有一个物理来源。
2. 移除公开 dataset profile，一次性迁移 WMT19 loader、所有脚本调用和测试。
3. 一次性迁移 `codec_bpe_path(root=..., artifact=...)`、BPE 训练脚本和测试。
4. 删除历史 prepared-store loader、selection、workflow 和 jobs。
5. 最后整理 job 参数和运行文档，不保留静默兼容分支。

每一步的完成标准是：公开入口可以导入，默认参数可以构造对象，相关脚本可以执行
`--help`，测试可以完整收集，Ruff 和目标 Python 版本检查通过。
