# Workspace Structure

`workspace` 把机器 profile、物理路径和已处理资产包装成稳定的逻辑对象。调用方只依赖
公开入口的参数和返回对象，不依赖机器目录、第三方缓存布局或脚本中间产物。

## Target Layout

```text
src/zhuyin/
  env.py                         # 机器 profile、workspace root 和临时环境上下文
  _locations/
    fudan.py                     # 复旦机器默认 homes 和 marker
    hz.py                        # 杭州 no-implement 占位；启用时单独补 profile 和测试
    us.py                        # US no-implement 占位；启用时单独补 profile 和测试
  datasets/
    aut.py                       # WMT19 TTS prepared Qwen2.5 AuT target 入口
    _aut_store.py                # prepared AuT manifest/index/payload 严格读取
    common_voice.py              # Common Voice source/filter/tokenizer 链式入口
    covost2.py                    # 自动下载的 canonical S2TT 验证入口
    libritts.py                   # 自动下载的 canonical TTS 验证入口
    online.py                    # 廉价在线 reject-replace 安全网与 duration predicate
    wmt19/streaming_s2st.py      # 双向 teacher 合成 waveform/codec snapshot 入口
    wmt19/translation_seed.py    # WMT19 pair 展开为双向 teacher-translation seed
    wmt19/moss_tts.py           # WMT19 MOSS-TTS waveform/text/codec 链式入口
    wmt19/qwen_tts.py           # prepared Qwen speaker-grid 按 text 聚合读取
  tokenizers/
    _codec_bpe_artifact.py       # BPE 训练默认值和 artifact 命名
    codec_bpe.py                 # tokenizer artifact 定位与加载
scripts/
  assets/
    observe.py                   # 逐项访问所有公开资产 loader 并输出结构化状态
  common_voice/
    tokenizer_view.py            # Common Voice tokenizer status/finalize 入口
  wmt19_tts/
    dynamic_view.py              # WMT19 MOSS/LongCat 在线视图性能 probe
    prepare.py                   # WMT19 TTS waveform store 入口
    codec_view.py                # WMT19 codec view 统一入口：longcat/dac/stable/unicodec
    bpe.py                       # WMT19 LongCat / Stable Codec BPE 入口
    filter.py                    # WMT19 过滤任务统一入口：speech/translation/speech-translation
    codec.py                     # LongCat / DAC / Stable Codec / UniCodec view 生成 workflow
    io.py                        # store 状态和报告 IO
    store.py                     # 标准 store dataset factory 和脚本 root 解析
  qwen_tts/
    speaker_grid.py              # 独立 Qwen TTS speaker-grid smoke 入口
    wmt19_speaker_grid.py        # WMT19 text × Qwen speaker-grid 物化入口
    codec_view.py                # Qwen speaker-grid LongCat/BiCodec 视图
    speech.py                    # 多 text-ref speaker assignment 与 Qwen TTS 物化 workflow
  anydataset_store/
    audio_duration.py            # anydataset store audio duration metadata 迁移
    longcat_view.py              # 通用 anydataset prepared audio store LongCat 视图
jobs/
  env.sh                         # 共享 runtime 环境解析：LOCATION、Python、cache、resource 默认值
  location.sh                    # 按 marker 自动推断 location，优先级 us > hz > fudan
  common_voice/tokenizer/*.sh    # Common Voice tokenizer 物化任务
  wmt19_tts/base.sh              # WMT19 TTS base store
  wmt19_tts/dynamic/*.sh         # WMT19 source-owned 动态视图 probe
  wmt19_tts/codec/*.sh           # LongCat / DAC / Stable Codec / UniCodec 视图
  wmt19_tts/filter/*.sh          # speech / translation / 组合过滤
  wmt19_tts/bpe/*.sh             # codec BPE 训练任务
  wmt19_tts/qwen_speaker_grid/*.sh # speaker-grid base store 及其派生表示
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
- Fudan 自动探测所需的文件系统 marker。
- `context()`、`location()`、`static_home()`、`dynamic_home()` 和 `datasets_home()`。

其他 location 只在 `_locations/` 保留 no-implement 占位文件，并保留公开 location 名称；
它们不提供默认 home、marker 或数据源。需要启用时在同一改动里补齐 profile、loader source 和测试。

数据集 export、模型 checkpoint 等具体资产路径不属于 `zhuyin.env`；它们由对应 loader 或
资源模块根据 workspace root 解析。

Fudan 的默认 home 和代码 checkout 都应位于共享 `/mnt` 树下，允许使用 pami201/pami202
这类共享挂载前缀；不要落到单台服务器本地 home。当前代码默认放在 `$DYNAMIC_HOME/repos/workspace`。
`HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE`、`ANYTRAIN_HOME` 和 `TORCH_HOME` 属于
runtime/cache 环境，由 `jobs/env.sh` 按 `$WORKSPACE_ENV_HOME` 统一派生，默认跟随
`$DYNAMIC_HOME/env/$WORKSPACE_CONDA_ENV`，不在具体 job wrapper 中重复定义。
共享 `/mnt` 环境按 CUDA、Python、框架版本和 GPU capability family 分类，不按服务器名
分类；完整约定见 [`docs/dev-env.md`](dev-env.md)。

环境函数按以下顺序纯解析路径：

1. 当前进程环境变量。
2. `LOCATION=fudan` 对应的默认值；使用默认 home 时发 `RuntimeWarning`。

`location()` 读取 `$LOCATION`，缺失时根据 marker 探测；多个 marker 同时满足时按
`us > hz > fudan` 选择。当前只有 Fudan 提供 marker 和默认 homes，因此自动探测实际只会落到 Fudan。
`static_home()`、`dynamic_home()` 和 `datasets_home()` 返回解析结果但不修改 `os.environ`。公开 loader
直接调用这些纯函数获得默认路径，不通过临时环境注入完成普通路径计算。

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

CoVoST 2 和 LibriTTS 是相互独立的在线验证入口，分别观察 S2TT 与 TTS；主训练数据仍由
S2ST 资源提供：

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

Prepared AuT 是独立的 map-style tensor store，不走 `anydataset`：

```python
prepared_aut(*, root=None, split="train", revision=DEFAULT_REVISION)
store_path(*, root=None, split="train", revision=DEFAULT_REVISION)
```

默认读取
`datasets_home() / "prepared_aut/wmt19_tts/qwen2_5-omni-7b/<revision>/<split>"`；显式
`root` 表示 `prepared_aut/wmt19_tts` 数据集根。teacher checkpoint/revision、Transformers
版本、feature schema、Qwen2.5 timing 和 16 kHz mono waveform 都由 manifest 固定，loader
不提供兼容或在线转换分支。完整 artifact 和 sample 契约见
[`docs/datasets/aut.md`](datasets/aut.md)。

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

双向合成结果由 `streaming_s2st` 资源读取。它使用独立默认 root，不应用 `moss_tts` 的旧
selection；`base`、codec view 和训练 loader 都保持 `translation_seed` 的 `2N` 长度，不再次
展开方向。LongCat 离线入口为 `python -m scripts.streaming_s2st.codec_view`。

WMT19 TTS 的公开入口不暴露物理 profile。资源族挂在
`zhuyin.datasets.wmt19` 下，公开调用顺序是 `resource.view(...).filter(...).load()`：

```python
from zhuyin.datasets.wmt19 import moss_tts, qwen_tts

moss_tts.waveform(root=None, split="train").filter("speech_translation_v1").load()
moss_tts.text(root=None, split="train").filter("speech_translation_v1").load()
moss_tts.codec(moss_tts.Codec.LONGCAT, root=None, split="train").filter("speech_translation_v1").load()
```

参数规则：

- 显式 `root` 始终读取标准 store。
- `root=None` 时，loader 根据当前 location 私有选择物理 source；Fudan 默认 source 读取标准 store。
- 其他 location 不保留 dataset source 目录；需要启用时在具体 loader 内注册 source 实现并补齐测试。
- 非默认 source location 临时读取已有标准 store 时，显式传 `root=...`。
- `.filter(...)` 是统一过滤入口：`str` 为 offline revision 名，`callable` 为 online
  predicate，序列按序组合。省略 `.filter(...)` 时使用当前 location 的默认规则（Fudan 为
  已发布的 `speech_translation_v1`）；location 未配置规则时 warning 并点名该
  location，然后读原始 store。显式 `.filter(None)` 只用于审计/构建完整 store。通用
  online predicate 见 `zhuyin.datasets.online`。

`root` 始终表示标准 WMT19 TTS 数据集根目录，其下包含 `base/`、`longcat/`、`dac/`、
`stable-1x46656_400bps/` 等逻辑视图。Stable Codec 的目录名包含 posthoc
quantizer preset；旧 `stable/` native-FSQ store 不在公开 loader 的兼容范围内。`root` 不表示
具体 view 目录，也不覆盖 location 默认 source registry。

Qwen TTS speaker-grid loader 读取已经按 flat cell 展开的物理 store，
并返回 source × text × speaker 的逻辑对象；WMT19 source/target 是每个 source
sample 内 text 轴上的 role 标签：

    qwen_tts.speaker_grid(root=..., split="train").load()
    qwen_tts.speaker_grid(codec=..., root=..., split="train").load()

loader 从 store root 的 `speaker_grid_manifest.jsonl` 读取并校验 speaker 顺序、原始
source index 和 role，不接受调用方重复传入 speaker ids。返回的 `SpeakerGrid`
保留 WMT19 source/target 的逻辑语言 metadata（默认 `zh/en`，可由 loader 参数覆盖），
通过 `grid.select(source=..., text=..., speaker=...)` 选择一个 source、可选 text slot
和可选 speaker；选择本身是惰性的，调用 `load(view=...)` 后才读取并 padding 对应区域。
waveform 和 codec view 返回相同 grid 类型，差异只在可读取的 `AudioItem.views`。

通用 speaker assignment 属于 `anydataset.dataset`；Qwen 物化组合位于
`scripts.qwen_tts.speech`。完整契约见
[docs/datasets/qwen_tts_speech.md](datasets/qwen_tts_speech.md)。

### Tokenizer Artifacts

artifact 定位和对象加载分成两个明确入口：

```python
codec_bpe_path(*, root=None, artifact=DEFAULT_ARTIFACT) -> Path
codec_bpe(path) -> CodecBPE
```

`codec_bpe_path()` 的 root 按以下顺序解析：

1. 显式 `root`。
2. `$BPE_CACHE_DIR`。
3. `static_home() / "bpe"`。

`codec_bpe()` 只加载调用方给出的准确 artifact 路径，不再次解释训练参数或环境变量。
`artifact` 是 artifact root 下的稳定相对路径。vocab size、codebook size 和 trainer 参数到
artifact 名的转换属于 BPE 训练服务，不暴露给普通加载方。这样训练配置和对象加载不会形成
两套重叠参数入口。

## Script Workflows

### Asset Observer

跨资源资产检查使用 `AssetRegistry` 维护逻辑资产树：分支只表达 namespace，叶子才注册真实
loader probe。观察入口只遍历树，不扫描函数名，也不进入 `zhuyin.env.context()` 修改当前环境。
MOSS codec、Stable quantizer 和 Qwen codec 叶子直接从对应 loader 的枚举展开，因此新增枚举
成员会自动进入对应分支：

```bash
python -m scripts.assets.observe
python -m scripts.assets.observe --level sample --only datasets/wmt19/qwen_tts/codec/longcat
python -m scripts.assets.observe --level resolve --only datasets/wmt19/moss_tts/codec
python -m scripts.assets.observe --strict
```

默认 `--level open` 会解析路径、调用 loader，并读取 dataset length、speaker-grid shape 或
tokenizer metadata；`resolve` 只检查入口、路径解析及路径存在性，`sample` 额外读取一个有界
样本并只输出结构信息（字段、view、type、length，以及 tensor dtype、shape、device），不展开
文本、音频或 tensor 内容。每个资产单独捕获并报告 `empty`、`missing`、`unsupported` 或
`error`，所以一个入口失败不会阻断后续入口。
MOSS-TTS 检查沿用 location 默认 filter，不通过 `.filter(None)` 把未发布 selection 隐藏成
成功。`--strict` 会在完整 JSON 输出后，因任意资产未 ready 而返回非零状态。

Common Voice tokenizer 的覆盖度查询和完整物化统一通过
`python -m scripts.common_voice.tokenizer_view status|finalize longcat`。脚本直接构造
`CommonVoice(...).tokenize("longcat")`，不另设函数式 source 或 tokenizer 兼容入口。

WMT19 TTS 的 prepare、codec、filter 和 BPE 规则放在 `scripts.wmt19_tts` 模块组中。`src`
只提供稳定 loader、路径解析和对象契约，不承接数据构建、过滤、模型推理或报告写入规则。

脚本层可以依赖 `anydataset` 和 `anytrain` 的公开接口，也可以依赖 `src` 的公开入口来拿到
具体逻辑对象。脚本目录尽量与 `src/zhuyin/datasets/` 的资源族对称：WMT19 TTS 相关
workflow 放在 `scripts.wmt19_tts`，Qwen TTS speaker-grid 相关 workflow 放在
`scripts.qwen_tts`。与 WMT19 资产布局、report 命名、物化顺序或筛选阈值相关的抽象优先放在
`scripts.wmt19_tts` 的 helper 模块中，不要反向塞进 `src/zhuyin/datasets/`。

无法对应单一 `src` 资源族的跨资源 store 维护、schema/metadata 迁移和兼容修补逻辑，统一放在
`scripts.anydataset_store`。资源族入口不内嵌这类兼容分支；需要修补旧 store 时显式运行对应
维护模块，让数据迁移和正常构建路径分开。

公开 prepare 脚本按 TTS、codec-view 和 BPE 三件事分开；codec-view 内部再用子命令选择
LongCat、DAC、Stable Codec 或 UniCodec。同一件事不再保留多个 location-neutral Python
入口。脚本按资源族分组，job 和文档使用 `python -m scripts.<family>.<entry>` 调用，不保留
旧根层脚本兼容入口。

公开脚本入口负责：

1. 定义该入口独有的 argparse 参数。
2. 把参数转换成 scripts 私有 workflow/helper 的严格类型参数。
3. 调用 workflow 并打印或写出顶层 summary。

重复的 store ready 检查、manifest 读取和 JSON/JSONL IO 放在 `scripts.wmt19_tts.io`。业务规则
不放进 IO helper。新增结构优先使用 `TypedDict`、普通不可变值或简单 callable class；需要
新增 dataclass 时按仓库约定先确认。

## Jobs

job wrapper 按逻辑对象、处理阶段和运行变体组织，例如
`jobs/wmt19_tts/codec/longcat.sh`。每个路径层级只表达当前位置缺失的信息，不重复父目录，
也不镜像 `scripts/` 的完整实现名称。wrapper 从自身路径定位并 source 根
`jobs/env.sh`，进入项目根目录，只调用一个真实 Python 模块；命令末尾保留 `"$@"`。
location profile 只定义路径 prefix 和 marker；共享 Python 环境、cache 和 workspace-owned
资源默认值由 `jobs/env.sh` 持有。GPU 选择和训练 launcher 属于具体 job wrapper，不写进统一
`scripts/`。

Common Voice LongCat tokenizer 使用
`jobs/common_voice/tokenizer/longcat.sh`，并调用唯一真实入口
`scripts.common_voice.tokenizer_view finalize longcat`。

WMT19 数据处理脚本统一使用 `--root` 表示数据集根目录。BPE 输出根使用 `--bpe-root`，与
输入数据集根分开；未传时由 `BPE_CACHE_DIR` 或 workspace 默认路径解析。

## Migration Order

迁移按公开契约向内推进，每一步完成后都应恢复完整测试收集：

1. 合并 `zhuyin.env` 实现，确保公开导入只有一个物理来源。
2. 移除公开 dataset profile，一次性迁移 WMT19 loader、所有脚本调用和测试。
3. 一次性迁移 `codec_bpe_path(root=..., artifact=...)`、BPE 训练脚本和测试。
4. 把 prepare/codec/filter/BPE 纯逻辑整理成 `scripts/` 私有 workflow，删除入口间重复 helper。
5. 最后整理 job 参数和运行文档，不在接口迁移期间保留静默兼容分支。

每一步的完成标准是：公开入口可以导入，默认参数可以构造对象，相关脚本可以执行
`--help`，测试可以完整收集，Ruff 和目标 Python 版本检查通过。
