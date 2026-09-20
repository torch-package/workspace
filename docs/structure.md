# Workspace Structure

`workspace` 把机器 profile、物理路径和已处理资产包装成稳定的逻辑对象。调用方只依赖
公开入口的参数和返回对象，不依赖机器目录、第三方缓存布局或脚本中间产物。

当前 WMT19 translation-to-speech 主线是 generated translation model-v2 selection 派生的
Qwen `cycle_v3` waveform、speech-quality decisions 和共享 tokenizer views。结构示例只展示这条
主线；`cycle_v2` rollback 与 `cycle_v1`/`random_v2` 历史资产只在数据集和资产文档中说明。

## Target Layout

```text
src/zhuyin/
  env.py                         # 机器 profile、workspace root 和临时环境上下文
  assets.py                      # 显式装配的原子 materialized-resource catalog
  _audio_tokenizer_bindings.py   # workspace 验收过的 shared tokenizer binding allowlist
  _model_factories.py            # workspace pinned model artifact 到 concrete factory 的薄装配
  _locations/
    __init__.py                  # location 文档与逻辑资产的解析、校验和显式报错
    _types.py                    # location 文档与资产声明的类型契约
    assets.yaml                  # 逻辑资产：parent(static/dynamic) + relative + 可选 format/locations
    fudan.yaml                   # 复旦顶层 homes、探测 marker 和资产覆盖
    hz.yaml                      # 杭州空占位（尚未声明 homes）
    local.yaml                   # 本地工作站：自己的 static/dynamic homes 和探测 marker
  datasets/
    _tokenization.py             # 逻辑资源到 shared materialized-view binding 的薄派生链
    common_voice.py              # Common Voice source/filter/tokenizer 链式入口
    covost2.py                    # 自动下载的 canonical S2TT 验证入口
    libritts.py                   # 自动下载的 canonical TTS 验证入口
    wmt19/wmt19.py               # 原生 WMT19 资源、过滤策略和动态链起点
    wmt19/translation.py         # WMT19 双向机器翻译资源
    wmt19/translation_speech.py  # generated translation 的 provider-neutral 双向 waveform 资源
    wmt19/synthesis.py           # source-owned provider-neutral waveform 派生视图
    wmt19/_qwen_speaker_grid.py  # prepared Qwen speaker-grid 私有实现
  tokenizers/
    audio_bpe.py                 # pinned audio-tokenizer BPE artifact 契约、定位与加载
scripts/
  _argparse.py                   # workflow 共用的严格数值参数解析
  _io.py                         # canonical、strict、atomic JSON report 写入
  _materialization.py            # growing upstream 的有界派生 follower
  _telemetry.py                  # 可选、与资源无关的 GPU 外部观测
  assets/
    _catalog.py                  # observer namespace/probe 与 materialized adapter
    _datasets.py                 # Common Voice、WMT19、Qwen 和 BPE 观察适配
    _preview.py                  # selector、字段摘要和有界音频 preview
    observe.py                   # schema-v1 observe/preview API 与 CLI
  common_voice/
    tokenizer_view.py            # Common Voice tokenizer status/produce 入口
  wmt19_tts/
    moss_longcat_probe.py        # WMT19 MOSS/LongCat 在线视图性能 probe
  qwen_tts/
    speaker_grid_smoke.py        # 独立 Qwen TTS speaker-grid smoke 入口
  wmt19/qwen_tts/
    speaker_grid.py              # WMT19 text × Qwen speaker-grid 物化入口
    tokenizer.py                 # Qwen speaker-grid LongCat/BiCodec/GLM4 视图
    bpe.py                       # BiCodec semantic BPE 训练与验收
  wmt19/
    translation.py              # 双向 Qwen translation status/produce
    translation_filter.py       # growing translation 的 model-v2 decision workflow
    translation_speech.py       # provider-neutral waveform status/produce
    translation_speech_tokenizer.py # provider-neutral token view status/produce
    translation_speech_audit.py # provider-bound speech-quality decision 生产与报告
  anydataset_store/
    audio_duration.py            # anydataset store audio duration metadata 迁移
    bicodec_global.py            # 已发布 BiCodec store 的 global stream 迁移
environments/
  default.yaml                    # 跨 location 共享的 runtime/profile、状态、约束和冲突清单
  _locations/<location>.yaml      # 该 location 对 default 的 runtime/profile 覆盖
  _common/                        # 显式 Python 安装、统一 pip-check/profile 验证和 manifest
  profiles/<id>/                  # 每个不兼容依赖闭包的安装入口与说明
jobs/
  env.sh                         # 共享 runtime 环境解析：LOCATION、Python、cache、resource 默认值
  location.sh                    # 按 marker 自动推断 location，优先级 hz > fudan > local
  _locations/profile.sh          # 私有 shell profile 分派协议
  _locations/fudan.sh            # 复旦共享 runtime、checkout、镜像和资源默认值
  common_voice/tokenizer/*.sh    # Common Voice tokenizer 物化任务
  wmt19_tts/dynamic/*.sh         # WMT19 source-owned 动态视图 probe
  wmt19/qwen_tts/speaker_grid/*.sh # speaker-grid waveform 及其派生表示/BPE
  qwen_tts/speaker_grid/*.sh     # 独立 Qwen TTS speaker-grid 任务
  wmt19/translation/**/*.sh      # translation、speech、tokenizer 与 audit workflow
docs/
  datasets/                      # 公开数据集契约
  dev-env.md                     # 开发环境、共享 /mnt env 和 cache 约定
  fdu-remote.md                  # 复旦远程 job、存储和 GPU 调参 runbook
  structure.md                   # workspace 总体边界和迁移顺序
  virtual-disk.md                # 全量云盘 / 本机 ring 片段与 chunk catalog 契约
```

`environments/` 管理依赖闭包，`jobs/` 只激活已经安装的闭包。profile ID 表达运行时能力，
`LOCATION` 只表达物理环境；两者不能互相替代。完整 profile 列表和安装契约见
[`../environments/README.md`](../environments/README.md)。

同一个公开导入路径只能有一种物理实现。`zhuyin.env` 使用单文件 `env.py`，不同时保留
`env.py` 和 `env/` 包。公开模块最多到第二级，不在 `zhuyin` 或 `zhuyin.datasets`
聚合导出具体入口。

## Public Contracts

### Environment

`zhuyin.env` 是机器相关公开信息的唯一所有者，并从私有
`src/zhuyin/_locations/<location>.yaml` 与 `assets.yaml` 读取已实现 location 的本地配置，包括：

- `Location.FUDAN` 的 location-wide `STATIC_HOME`、`DYNAMIC_HOME` 默认值。
- `filter_cache_roots()` 的 location-owned filter cache 发现根；第一项是
  `ANYDATASET_HOME` 对应的规范根，后续项只用于观察历史 generation。
- Fudan 自动探测所需的文件系统 marker。
- `context()`、`location()`、`static_home()`、`dynamic_home()`、`datasets_home()` 和
  `filter_cache_roots()`。

每个 location 的顶层 home、探测 marker 和资产覆盖只写在 `_locations/<location>.yaml`；跨 location
复用的逻辑资产写在 `assets.yaml`。location 覆盖只允许收窄 `parent` / `relative` / `format`，不能新增
或替换资产名。新增 location 时，在同一改动里补齐对应文档、探测函数和测试。

数据集 export、模型 checkpoint 等具体资产路径不属于 `zhuyin.env`；它们由对应 loader 或
资源模块根据 workspace root 解析。

Fudan 的规范逻辑 home 和代码 checkout 都位于 pami202 共享树下；其他共享盘上的实体通过规范
逻辑路径内的文件系统软链接接入，不成为 loader 或 job 的第二套路径。不要落到单台服务器本地
home。当前代码默认放在 `$DYNAMIC_HOME/repos/workspace`。
`HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE` 属于 runtime/cache 环境，由 `jobs/env.sh`
按 `${STATIC_HOME}/huggingface` 统一派生（跨 env 共享，避免每个环境重复下载）；
`ANYTRAIN_HOME` 和 `TORCH_HOME` 按 `$WORKSPACE_ENV_HOME` 派生，默认跟随
`$DYNAMIC_HOME/envs/$WORKSPACE_CONDA_ENV`，不在具体 job wrapper 中重复定义。
共享 `/mnt` 环境默认只按 Python 和 CUDA runtime 分类，明确依赖冲突时才增加用途后缀；
完整约定见 [`docs/dev-env.md`](dev-env.md)。

环境函数按以下顺序纯解析路径：

1. 当前进程环境变量。
2. `LOCATION=fudan` 对应的默认值；使用默认 home 时发 `RuntimeWarning`。

`location()` 读取 `$LOCATION`，缺失时根据 marker 探测；多个 marker 同时满足时按
`hz > fudan > local` 选择。先匹配集群 marker，未匹配时使用 local 的 homes；显式 LOCATION 和 home overrides 优先。
`static_home()`、`dynamic_home()`、`datasets_home()` 和 `filter_cache_roots()` 返回解析结果但不修改
`os.environ`。公开 loader 直接调用这些纯函数获得默认路径，不通过临时环境注入完成普通路径计算。
`filter_cache_roots()` 不改变 AnyDataset 的单一写入根；当显式 `ANYDATASET_HOME` 不等于 location
默认主根时，只返回该显式根，避免把其他 location 的历史 cache 混入当前进程。

### Model Artifacts

`zhuyin.models.Artifact` 是 workspace 具体模型的统一不可变契约。声明固定逻辑名称、Hugging
Face repo 和 40 位 commit revision；默认物理路径是
`$MODELS_HOME/<name>/<revision>`，未设置 `$MODELS_HOME` 时使用
`static_home() / "models"`。`path()` 和 `status()` 只解析或检查，不创建目录、不导入
`huggingface_hub`，也不加载模型；`ensure()` 才允许下载。

`ensure()` 在目标同级取得进程锁，把 pinned snapshot 下载到隔离临时目录，写入
`.workspace-model.json` 后原子发布。重复和并发调用复用同一 ready 目录；失败的临时目录不会被
loader 当作 ready。现有目录缺少 manifest、manifest identity 不匹配或没有 payload 时明确报错，
不会覆盖或回退到第三方 cache。`local_files_only=True` 仍经过相同发布流程，只限制 downloader
从已有 Hub cache 读取。

显式 `model_path` 只是 canonical target override，不是未校验的本地模型入口。该目录必须已经由
相同 `Artifact` 发布，并包含完全匹配的 workspace manifest；裸 Hugging Face snapshot 或另一个
repo/revision 的目录会报 `ArtifactConflictError`。导入外部 snapshot 时应先通过同一 artifact
发布契约生成 manifest，不允许 provider 绕过 identity 校验。

自定义 repo 使用 `Artifact.custom(prefix, repo, revision)`；其逻辑名称含 repo identity digest，
因此不同 repo 即使 revision 相同也不会共享物理目录。provider identity 继续只由模型语义决定，
机器路径和 download cache 不进入 identity。

模型 artifact 发布后保持只读语义。LongCat 必须生成指向 checkpoint 的运行时 YAML，因此
workspace 把这类派生文件放到
`$ANYTRAIN_HOME/workspace-model-runtime/<artifact>/<revision>/<source-digest>`，只从 artifact
链接 checkpoint，不在 artifact 内创建 `configs/`。Qwen translation 的模型 loader 和 token
estimator、Qwen TTS 的 provider 和 prompt estimator 都先解析同一个 workspace artifact，再用
`local_files_only=True` 从本地路径加载。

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

source = CommonVoice(root=None, language="en", split="train")
dataset = source.load()
source.quality_decisions().produce(device="cuda:0")
tokens = source.quality().tokenize("longcat").filter(token_rule)
```

`CommonVoice.language` 和 `split` 共同选择单个逻辑资源，默认 token store 按
`<tokenizer>/<language>/<split>` 分仓。`CommonVoice.root` 只选择 raw source；
`.tokenize(..., root=...)` 的 `root` 是精确的 canonical token store。decision 始终扫描当前阶段的
完整 source universe；tokenizer 同样物化完整 source universe。上游 speech selection 和 token view
自身的下游过滤都只在读取边界按 `sample_id` 投影，不改变 token store 的路径或 identity。完整契约见
[`docs/datasets/common_voice.md`](datasets/common_voice.md)。

CoVoST 2 和 LibriTTS 是相互独立的在线验证入口，分别观察 S2TT 与 TTS；Emilia 是官方 gated
多语言训练语音入口；UniST 提供英中配对 GLM4/BiCodec token；当前 S2ST 主训练数据由 WMT19
generated-translation speech 资源提供：

```python
from zhuyin.datasets.covost2 import CoVoST2
from zhuyin.datasets.emilia import Emilia
from zhuyin.datasets.libritts import LibriTTS
from zhuyin.datasets.unist import UniST

CoVoST2().load()  # zh-CN -> en, validation
LibriTTS().load()  # dev-clean
Emilia(language="zh", subset="emilia").load()
UniST().load()  # paired source/target codec tokens
```

这些入口通常返回惰性 `AnyDataset`。UniST 是例外：首次打开时会准备 Hugging Face raw source，
但必须先存在完整的静态 selection；repo、物理 config / shard pattern 和 cache 路径不进入公开
参数。CoVoST 2 返回 source audio/source transcript/target translation，LibriTTS 和 Emilia 返回
default audio/text，UniST 返回 source/target text 与 codec token；waveform 资源都由 AnyDataset row
mapping 携带真实 duration。完整契约见
[`covost2.md`](datasets/covost2.md)、[`libritts.md`](datasets/libritts.md) 和
[`emilia.md`](datasets/emilia.md)、[`unist.md`](datasets/unist.md)。

原生 WMT19 文本入口以 `WMT19` 作为唯一 raw source load 语义，并通过完整 published
policy 打开 committed decisions：

```python
from zhuyin.datasets.wmt19 import WMT19
from zhuyin.datasets.wmt19.wmt19 import Filter

source = WMT19(split="train")
source.load()                              # 完整 pinned raw universe
source.with_policy(Filter.DEFAULT).load()  # lightweight accept selection
source.with_policy(Filter.MODEL_V1).load() # lightweight -> model-v1
source.with_policy(Filter.MODEL_V2).load() # raw -> model-v2
```

默认 policy 是 anydataset 的 WMT19 translation quality，不包含模型规则；`MODEL_V1`
在轻量 stage 后增加 pinned 中文 GEC 和英文 CoLA batch stage，`MODEL_V2` 从 raw
universe 直接运行双语质量 stage。其他语言对只使用 `WMT19(...).load()` raw 入口。完整契约见
[`docs/datasets/wmt19.md`](datasets/wmt19.md)。

`Filter.MODEL_V2` 不复用轻量 accept 分区；它从 raw pair 开始，用保守硬规则、软 review
路由和固定 Bicleaner zh-en checkpoint 生成新的三分区 cache。公开 loader 只选 accept，
模型依赖保持可选并在 worker 内延迟加载。

新 WMT19 waveform/token 视图统一从原生 source-owned 资源派生，不再暴露脱离 source 的
prepared MOSS-TTS dataset 入口：

```python
from zhuyin.datasets.wmt19 import WMT19

source = WMT19(split="train")
speech_all = source.synthesize("moss")
text_rule.bind(dataset_factory=source.load).produce(device="cpu")
speech_all.produce()
speech_rule.bind(dataset_factory=speech_all.load).produce(device="cpu")
speech = source.filter(text_rule).synthesize("moss").filter(speech_rule)
tokens = speech.tokenize("longcat")
tokens.produce()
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

zh_en = (
    translations()
    .direction(source=Lang.ZH, target=Lang.EN)
    .synthesize("qwen")  # cycle_v3
)
zh_en.produce()
fixed_branch = zh_en.load()
quality_tokens = zh_en.quality("generated").tokenize("longcat")
quality_tokens.produce()

# Atomic read entrances used by source-owned asset registration.
translation(split="train", source="zh", target="en").load()
translation_speech(split="train", source="zh", target="en").load()

# Training-facing fixed cycle_v3 prefix over zh-en and en-zh.
training_data = translation_speech_dataset(provider="qwen").load()
```

新 translation-speech 资源把 model-v2 translation `accept` selection 作为 TTS 的物理输入；
speech quality 不再隐式添加翻译规则，也不创建独立 tokenizer store。每个 tokenizer 物化当前
已发布 waveform 的完整 `sample_id` universe（selected-input lineage 下是过滤后的稀疏子集）；
`.quality("generated").tokenize(...)` 只把 speech-quality selection 投影到
同一 token store。model-v2 selection identity 进入 waveform input ID，speech-quality identity 只属于
decision/reader projection。旧 Qwen lineage 只能显式选择。每个方向拥有独立的 committed waveform
和 tokenizer prefix、producer lock 与恢复状态。训练 factory 合并两个 fixed prefix，保留方向前缀的
sample identity。完整契约见
[`docs/datasets/wmt19.md`](datasets/wmt19.md)。

speech-quality decision 是独立生产阶段。`scripts.wmt19.translation_speech_audit` 的 `follow`
子命令追随 growing waveform，并调用资源自己的 `quality_decisions("generated").produce(...)`；`audit` 验收
固定前缀，`status` 只读。`.quality("generated")` 在读取边界投影 `accept`。这些入口不创建过滤后的
waveform/tokenizer 副本，也不重新应用 translation filter。

Qwen TTS speaker-grid loader 读取已经按 flat cell 展开的物理 store，
并返回 source × text × speaker 的逻辑对象；WMT19 source/target 是每个 source
sample 内 text 轴上的 role 标签：

    qwen_speaker_grid(root=..., split="train").load()
    qwen_speaker_grid(tokenizer=..., root=..., split="train").load()

loader 从 store root 的 `speaker_grid_manifest.jsonl` 读取并校验 speaker 顺序、原始
source index 和 role，不接受调用方重复传入 speaker ids。公开资源对象 `QwenSpeakerGrid`
保留 WMT19 source/target 的逻辑语言 metadata（默认 `zh/en`，可由 loader 参数覆盖），
通过 `grid.select(source=..., text=..., speaker=...)` 选择一个 source、可选 text slot
和可选 speaker；waveform 选择是惰性的，调用 selection 的 `load()` 后才读取并 padding 对应区域。
waveform 和 tokenizer view 返回相同 grid 类型，但 tokenizer consumer 直接遍历 manifest-validated
`grid.cells`，再从 `AudioItem` 读取对应 tokenizer view，不调用 waveform selection loader。

通用 speaker assignment 属于 `anydataset.dataset`；正式 WMT19/Qwen 物化组合位于
`scripts.wmt19.qwen_tts.speaker_grid`。完整契约见
[docs/datasets/wmt19/qwen_tts.md](datasets/wmt19/qwen_tts.md)。

### Tokenizer Artifacts

普通调用方通过 `zhuyin.tokenizers.Artifact` 选择并加载 audio-token BPE artifact：

```python
from zhuyin.tokenizers import Artifact

artifact = Artifact(tokenizer="longcat", requested_vocab_size=100_000)
path = artifact.path()
tokenizer = artifact.load()
```

`Artifact()` 默认选择已发布的 `100k` LongCat semantic BPE；`tokenizer`、`stream`、
`requested_vocab_size`、`min_frequency`、`max_token_length` 和 `sample_limit` 可以显式选择其他
已物化配置。`codebook_sizes` 由 workspace 验收过的 tokenizer stream binding 推导，不接受调用方
重复声明。`path()` 只解析路径，`load()` 在读取 AnyTrain tokenizer 前校验 workspace manifest、
state format/path/byte count/SHA-256、source provenance、trainer 参数和实际 vocabulary。
底层 root 按以下顺序解析：

1. 显式 `root`。
2. `$AUDIO_BPE_HOME`。
3. `static_home() / "bpe"`。

旧 `$BPE_CACHE_DIR` 不再是 fallback；设置它会明确报错并要求迁移到 `$AUDIO_BPE_HOME`。
不保留旧公共兼容入口。

资产树把 tokenizer 的模态和配置分层表达为
`audio_tokenizers/longcat/bpe/<parameter-name>`。observer 可以注册多个
`Artifact`；最后一级由 vocab、frequency、token length、derived codebook 和 sample limit
参数生成。目前发布的 vocab 配置包括 `100k`、`10k` 和 `1k`，所有配置共用
`zhuyin.tokenizers.Artifact` 入口。

## Script Workflows

### Asset Observer

跨资源资产检查使用 `ObserverCatalog` 维护逻辑资产树：一个节点可以同时注册自身 loader probe
并挂接派生 view。独立物化资源由各自 read module 提供不可变 family/variant/factory declaration，
`builtin_materialized_asset_catalog()` 按固定顺序显式装配为 `MaterializedAssetCatalog`；结果不依赖
调用前导入过哪些模块，也不扫描 package。组合链和 training convenience factory 不注册额外资产。
观察入口不扫描函数名，也不进入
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
source catalog 的 registration 只返回原始 AnyDataset `MaterializationStatus`；上述状态名只由
observer 转换。`resolve` 不调用 dataset/grid loader，materialized resource 也只构造一次并执行
只读 `status()`。所有在 open、describe 或 preview 阶段打开且提供 `close()` 的对象，都在成功和
异常路径关闭；关闭失败不会替换原始检查异常。
`--strict` 会在完整 JSON 输出后，因任意资产未 ready 而返回非零状态。动态 MOSS/LongCat
链的生命周期和性能检查使用 `scripts.wmt19_tts.moss_longcat_probe`。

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
LongCat 保留 `semantic`、`acoustic` 的各自 shape，BiCodec 保留 `semantic`、`global`，GLM4
按 canonical `[frame, codebook]` Tensor 展示，不套用其他 codec 的 mapping contract。
普通 `observe()` 从不调用 browser，也从不包含 WAV bytes 或其他样本 payload；它只带有
`preview_supported` capability marker，供上层在用户点击后延迟请求 descriptor。

Common Voice tokenizer 的覆盖度查询和完整物化统一通过
`python -m scripts.common_voice.tokenizer_view status|produce longcat`。脚本直接构造
`CommonVoice(...).tokenize("longcat")`，不另设函数式 source 或 tokenizer 兼容入口。

WMT19 speech 的普通构造和物化直接使用 `WMT19().synthesize(...).tokenize(...)`；
`scripts.wmt19_tts` 只保留 `moss_longcat_probe` 动态链性能入口。原子报告和可选 GPU
观测分别由 `scripts._io`、`scripts._telemetry` 提供。历史 prepared-store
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

物化状态直接使用 AnyDataset 的公开 status/provenance 契约，不以 `.ready` shortcut 推断可读性。
跨 workflow 的 JSON report 统一通过 `scripts._io.write_json()` 严格、原子写入；业务 report
schema 留在拥有该 workflow 的模块。

## Jobs

job wrapper 按逻辑对象、处理阶段和运行变体组织，例如
`jobs/wmt19_tts/dynamic/moss_longcat_probe.sh`。每个路径层级只表达当前位置缺失的信息，不重复父目录，
也不镜像 `scripts/` 的完整实现名称。wrapper 从自身路径定位并 source 根
`jobs/env.sh`，进入项目根目录，只调用一个真实 Python 模块；命令末尾保留 `"$@"`。
location profile 只定义路径 prefix 和 marker；共享 Python 环境、cache 和 workspace-owned
资源默认值由 `jobs/env.sh` 持有。wrapper 不设置可见设备；GPU 分配由调度器或提交命令决定，
Python 入口只解释显式 execution 参数。

Common Voice LongCat tokenizer 使用
`jobs/common_voice/tokenizer/longcat.sh`，并调用唯一真实入口
`scripts.common_voice.tokenizer_view produce longcat`。

WMT19 translation-to-speech 当前使用：

```text
jobs/wmt19/translation/qwen3.sh
jobs/wmt19/translation/filter/model_v2.sh
jobs/wmt19/qwen_tts/translation_speech.sh
jobs/wmt19/translation/speech/audit.sh
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh
```

Qwen wrapper 默认 `cycle_v3`；旧 lineage 必须显式选择。provider-neutral
`jobs/wmt19/translation/speech/{produce,tokenize}.sh` 只用于明确指定的其他 provider，不定义当前
Qwen 主线。

WMT19 动态 probe 的 `--root` 表示隔离的 `wmt19/moss_tts` 资源族目录；不接受旧
`wmt19_tts/base` prepared-store root。

## Change Gates

后续结构变化继续遵守以下 gate：

1. 先固定公开资源、输入、provider 和 output identity，再修改实现或物理路径。
2. 输出语义变化发布新 identity/store；运行中的 translation generation 不原地重解释。
3. scripts 与 jobs 同批切换真实入口，不保留旧 module alias 或 runtime alias。
4. 完成 focused/full tests、Ruff、BasedPyright、shell syntax 和引用扫描后再发布 revision。

公开入口必须可导入，read/status 不加载模型，相关脚本可执行 `--help`，错误在拥有约束的
入口明确暴露。
