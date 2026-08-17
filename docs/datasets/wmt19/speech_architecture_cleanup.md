# Historical: WMT19 Speech Architecture Cleanup

> Status: archived implementation record. This document preserves the migration
> reasoning and the names that existed during the 2026-08-12 cleanup. It does not
> define current defaults, production commands, lineage selection, or asset status.
> Use [`../wmt19.md`](../wmt19.md), [`qwen_tts.md`](qwen_tts.md),
> [`../../../WORKFLOW.md`](../../../WORKFLOW.md), and
> [`../../../jobs/README.md`](../../../jobs/README.md) for the current contract.

The current Qwen translation-speech mainline is `cycle_v3`. It consumes model-v2
translation `accept`, uses vLLM-Omni, follows growing waveform branches to publish
reusable speech-quality decisions through `translation_speech_audit.py`, and applies them through `.quality()` at the
read boundary. References below to a `cycle_v1` default or a prefix-only experimental
audit describe an earlier repository state.

本文记录 WMT19 speech 模块逐项审查后已经确认并实现的边界和实施顺序。下文使用旧路径作标题时
表示迁移前审查对象；当前路径和仍需 GPU 验收的工作分别以 Implementation Status、Target Layout
与 `docs/experiments/todo.md` 为准。

## Implementation Status

截至 2026-08-12，AnyTrain/AnyDataset 共享契约和 workspace 主体迁移已经落地：WMT19 source
identity/direction/filter policy、shared `FilterPipeline`、pinned tokenizer binding、provider-neutral
translation speech/tokenizer CLI、asset catalog/observer、speaker-grid workflows、atomic report I/O、
bounded follower、telemetry、quality policy、Spark v2 identity 以及 audit typed CLI 均已有 focused
回归。旧 `_filtering.py`、prepared-store/translation-seed/longcat-view 入口、Qwen 专属 Python CLI、
旧 speech audit/dynamic probe/telemetry 入口和 provider-specific runtime aliases 已删除。

2026-08-13 复查后删除了 workspace-private runtime implementation resolver。生产配置从未声明
location/device implementation override；保留泛型 entry、capability 和 override registry 只是在为
未使用的扩展点付费。当前 produce/evaluate 直接使用 workspace pinned factory，并在执行边界调用
`anydataset.runtime.resolve_devices()`；status/ready/load 等读取路径不解析设备或加载模型。GPU 数据生产
和质量审计仍维护在 `docs/experiments/todo.md`，不属于本结构迁移的代码完成度。

## Goals

- 保持公开派生链为 `WMT19().synthesize(...).tokenize(...)`，不恢复独立的旧 `moss_tts`
  loader、prepared-store fallback 或顶层聚合导出。
- workspace 只持有 WMT19 逻辑对象、固定资产、路径、identity 和轻量组装。
- provider 无关的编排、音频协议和模型适配下沉到对应的通用工程。
- provider identity 必须描述会改变输出的模型、revision、参考输入和编码参数，不能包含机器绝对路径。
- 缺少资产、revision 或 store 契约不匹配时明确失败，不做静默兼容。

## Ownership

| Layer | Owns | Does not own |
| --- | --- | --- |
| `workspace/src` | WMT19 入口、固定资源、环境覆盖、逻辑 lineage、provider identity、稳定返回对象 | 通用推理实现、构建 workflow、location 专属路径 |
| `workspace/scripts` | 构建、过滤、物化、迁移、manifest 发布和报告 | 公共 loader 契约、模型内部实现 |
| `anydataset` | canonical sample/provider 协议、通用 source-reference 编排、speaker/grid 数据能力、通用音频加载与输出包装 | WMT19 路径、lineage、角色语言规则 |
| `anytrain` | 模型加载与推理、模型真实 prompt/token cost、TTS capability | AnyDataset row 解析、WMT19 store 布局 |

本记录明确列出的 AnyDataset/AnyTrain 改动已经逐项确认；超出这些条目的 shared API 变化仍需另行确认。
本地清理不能通过复制第三方实现来规避该边界。

## Runtime And Device Dispatch

location、device 和逻辑资源保持正交，但不再通过 workspace 自建 registry 连接：

- provider/tokenizer 名称直接选择 workspace 验收过的 pinned factory；需要测试或专用调用替换 provider
  时，使用资源已有的显式 `bind(factory)` 或直接向 workflow 传 factory，不设置全局 override。
- `LOCATION` 和 private profile 只负责 home、mirror、cache 和 runtime family，不隐式替换 Python
  implementation。不同实现如果会改变 token、waveform、score 或编码 bytes，必须成为显式 provider
  binding 并发布新的 provider/content identity。
- `status()`、`ready()` 和普通已发布 store 的 `load()` 不解析设备，也不加载模型；只有
  `produce()`/`evaluate()` 调用 `anydataset.runtime.resolve_devices()`，并把冻结设备序列交给 AnyDataset。
- device、cache、绝对路径和 worker 数本身不进入 source/store identity。
- shell 和 location profile 不设置 `CUDA_VISIBLE_DEVICES`。已有值只表示调度器/调用 shell 给予的可见
  范围；未设置时 `device="auto"` 探测当前可见设备。多张可见 GPU 默认一张卡一个 producer process，
  worker 内只看到自己的卡并统一使用本地 `cuda:0`；CPU/MPS 或显式单设备仍是一个 process。
- 显式 `--device`/`--devices` 只覆盖当前 workflow 的 execution request；删除 Qwen 的 `--device-map`，
  不允许它绕过统一的一卡一进程分配。CLI、job wrapper 和 location profile 都不自行展开 worker 列表。
- `fudan` 是当前唯一拥有物理默认值的 location 实现；`us`、`hz` 保留同形 placeholder。显式选择未实现
  location 时，调用方可以同时给出 `STATIC_HOME`/`DYNAMIC_HOME` 使用中立 runtime；缺少必需物理值时
  明确失败，不静默回退到 Fudan。未来实现只新增对应私有 profile 和 override mapping，不新增 location
  专属公开入口或 job wrapper。

### `env.py`, `_locations/` and `jobs/env.sh`

- `src/zhuyin/env.py` 继续是公开的纯解析层：`location()`、`static_home()`、`dynamic_home()` 和
  `datasets_home()` 不修改 `os.environ`；`context()` 只给确实依赖环境变量的第三方边界临时注入值。dataset
  resource、script config 和 status 路径不为“保险”包一层 context。
- `src/zhuyin/_locations/_types.py` 只定义 location module 的同形协议；`fudan.py` 拥有 Fudan homes、marker
  和历史只读 filter roots，`us.py`/`hz.py` 保持显式 placeholder。registry 固定公开 names 和检测优先级，
  只过滤未实现 profile 的 defaults，不吞掉调用方显式选择未实现 location 时的错误。
- Python location profile 只描述 workspace physical roots/markers；shell `jobs/_locations/*.sh` 只描述 runtime
  激活、checkout fallback、mirror 和 workspace-owned resource defaults。两者名称对应但不互相 source，避免
  Python loader import shell policy或 shell 复制 Python path resolution。
- `jobs/location.sh` 只在 `LOCATION` 未设置时运行 marker detection；`jobs/env.sh` 负责一次性 activation、
  解析并 export homes/cache，再 dispatch private shell hooks。重复 source 是 no-op；override 必须在第一次
  source 前给出。下游项目只 source 自己的 `jobs/env.sh`，由其组合本入口，不同时 source 两层环境。
- `jobs/_locations/profile.sh` 是唯一 shell dispatch table；Fudan 的 `/mnt`、shared runtime 校验和 HF mirror
  不得出现在根 env、Python scripts 或普通 wrappers。未来 US/HZ profile 复用同一 hook contract；没有真实
  默认值前不添加假路径、空实现或 fallback。
- location profile 可以为某个 logical entry 提供 implementation/execution override mapping，但选择和校验
  仍由上一节的 Python resolver 完成；环境层不 import provider、不加载模型，也不把 override 展开成大量
  entry-specific shell variables。

### Package facades and `_compat.py`

- 根包 `zhuyin/__init__.py`、`zhuyin.datasets/__init__.py` 和 `zhuyin.tokenizers/__init__.py` 继续只保留
  模块文档，不聚合导出具体入口。`zhuyin.datasets.wmt19` 是约定中的二级公开资源 facade，应显式导出
  stable logical resources、构造入口和公开返回类型，但不依赖 import side effect，不导出 manifest/path
  helper、provider factory、checkpoint 常量或 workflow helper，也不使用动态 `__getattr__` 聚合。
- WMT19 facade 至少保留 `Filter`、`WMT19`、`WMT19Translations`、`WMT19TranslationDirection`、
  `WMT19TranslationSpeech`、`WMT19TranslationSpeechCollection`、`SpeechSynthesis`、`translations` 和
  `translation_speech_dataset`。内部 materialized asset factory `translation()`/`translation_speech()`
  由显式 catalog 装配，不进入 facade。
- 项目最低 Python 已是 3.12，本地 `_compat.StrEnum` 与标准库 `enum.StrEnum` 的 `auto()` 小写值、字符串
  行为和 `str` subtype 语义一致。删除 `_compat.py`，`Location`、WMT19 `Filter` 和 speaker-grid tokenizer
  enum 直接导入标准库；测试固定 `.value`、`str()`、JSON 和 CLI 解析结果。

## Provider Semantics

“paired speech”不是一个足够精确的 provider 条件。当前 provider 分成两类：

| Provider | Source/target relation | Composition |
| --- | --- | --- |
| Qwen CustomVoice | source 和 target 按各自 speaker 独立生成 | role-local `QwenTTSProvider` |
| MOSS | 先生成 source，target 参考对应 source audio | `SourceReferenceTTSProvider` + MOSS backend |
| Spark | source 使用显式 bootstrap reference，target 参考生成的 source | `SourceReferenceTTSProvider` + Spark backend |
| CosyVoice | source 使用固定 prompt，target 参考生成的 source audio/text | `SourceReferenceTTSProvider` + CosyVoice backend |

因此不新增含义模糊的 `PairedTTSProvider`。AnyDataset 现有的
`SourceReferenceTTSProvider` 只表达 source-first、target-reference 条件；Qwen paired speech
不满足这个条件，不应强行套入。

目标组合形式为：

```python
SourceReferenceTTSProvider(
    backend=backend,
    source_role=source_role,
    target_role=target_role,
)
```

backend 只实现：

```python
synthesize_source_batch(texts)
synthesize_target_batch(texts, *, source_texts, source_audio)
```

## Module Decisions

### `wmt19.py`

- 保留 `WMT19` 作为唯一 canonical source-owned chain；它把 transform universe 与 read-time
  selection 分离，且 filter 不改变 waveform/token store identity，这个总体契约是正确的。
- 当前存在两个同名但语义相反的入口：`WMT19().load()` 返回 raw universe，模块函数
  `wmt19.load()` 默认返回 filtered universe。新代码统一使用 `WMT19`；`raw()`/`load()` 兼容入口
  在内部调用方迁移及既有 filter cache/decision catalog 切换完成后删除，不继续扩展两套 API。
- `WMT19` 应公开一个无 I/O 的 pinned `spec`/source identity，并由同一 source binding 负责 split、
  language pair、revision 和 semantic load options。translation、synthesis 和 workflow 不再访问
  `_DatasetFactory` 或各自拼 source id。
- workspace 保留 split 的 derived-store path 安全约束；语言和 WMT preset 规范化交给
  `Preset.WMT19.spec()`。`load_options` 必须拒绝重复/reserved key，并区分改变数据内容的 semantic
  option 与 cache、download、credential 等 operational option；后者不得改变 source identity。
- `Filter` 表达的是 published policy，不是单个 `FilterRule`。当前 `MODEL_V1` 在 `load()` 中表示
  `lightweight -> model_v1` 两级 policy，但 `filter_rule(MODEL_V1)` 只返回第二级 stage，语义冲突。
  使用一个 workspace-private policy registry 明确 stages：`DEFAULT=(lightweight,)`、
  `MODEL_V1=(lightweight, model_v1)`、`MODEL_V2=(model_v2,)`；script 和 loader 不再分别手写分支。
- WMT-specific language roles、模型 revisions、阈值、stage order、selected labels 和发布 identity
  留在 workspace。通用 `TranslationQuality` predicate 继续来自 AnyDataset；model-v1/v2 实现移入
  `wmt19` 资源族内部的 filter implementation 模块，不继续以顶层 `_wmt19_*` 文件暴露。
- published filter identity 不能只依赖一个约定人工升级的 name。rule id、version 和 content id
  应明确覆盖 pinned profile/模型/阈值/顺序；改变 identity 时显式迁移 cache，不把旧 generation
  静默解释为新 policy。
- consumer `load()` 不应在 cache miss 时通过 `FilterRule.apply()` 下载模型或启动重过滤。目标路径
  是 workflow 显式 `produce()` decisions，resource 只 `open()` committed selection；现有阻塞 cache
  先保持可读，再迁移为 decision catalog，不能在读取时偷偷回退生产。
- `_filtering.py` 的 ordered decision intersection 同时被 WMT19、synthesis 和 tokenization 使用，
  已经是通用 Selection 组合能力。短期 workspace 方案是继续隔离该 helper；推荐在 AnyDataset
  Selection 清理稳定后提供一等 filter/selection pipeline，统一 universe rebase 和资源生命周期，
  然后删除 workspace 复制层。
- `WMT19.synthesize()` 作为 chain transition 保留，但不继续拥有 CosyVoice/MOSS 等 provider 的全部
  参数和默认值。provider-specific config/binding 由 `synthesis.py` 持有，`WMT19` 只传 source、
  provider binding 和少量通用路径参数。

### `_wmt19_model_quality.py`

- 当前 447 行实现中的中文 GEC、英文 acceptability、文本校验、空白归一化、编辑距离、Transformers
  输出解析和 metrics 组装，与 AnyDataset 已有的 `ChineseGEC`、`TextAcceptability` 基本重复。
  这不是 WMT19 provider：它不生成或变换 sample，而是返回 quality decision；目标边界应继续是
  `anydataset.quality` predicate + workspace policy/factory。
- 不能直接把当前两个 batched class 替换成 AnyDataset 现有类。现有共享 predicate 只实现逐 sample
  `__call__()`；`QualityChain.call_batch()` 会逐条调用它们，使当前一次 Transformers batch 退化为
  N 次推理。共享实现也未暴露 model revision、input token limit、GEC `max_new_tokens`/
  deterministic generation 参数和 CUDA dtype，无法保持已发布 model-v1 的精确行为与吞吐。
- 两边的 role/lang、默认 model、阈值计算、flag 名称、metrics 主体和 `QualityChain` label 转移兼容；
  `source_zh_gec=reject` 后 `target_acceptability=accept` 仍会得到 `review`。workspace 额外记录 model
  revision；GEC 编辑距离算法结果等价，但当前 workspace 优先用 RapidFuzz。
- workspace-local 方案是保留这两个 batched wrapper，并仅把模块移入 `wmt19` 资源族；代价是继续维护
  一套共享库已有的模型适配、输出解析和审计结构。已确认采用共享库方案：扩展 AnyDataset 的
  `ChineseGEC`、`TextAcceptability`：原生实现 `call_batch()`，显式接收 revision 和有界推理参数，
  保持 invalid sample 的位置映射和批量输出校验，并在 metrics 中记录 pinned revision。
- AnyDataset 能力补齐后，workspace 只保留 source/target role、language、model/revision、阈值、stage
  order、device/dtype runtime 选择、filter id/version/content id 和 factory。模块移到
  `src/zhuyin/datasets/wmt19/` 内，不继续公开 `BatchedChineseGEC`、`BatchedTextAcceptability` 或任何
  Transformers 输出 helper；旧 filter identity 和已物化 generation 保持不变。
- 回归测试必须同时断言：每个 child predicate 每 batch 只调用一次模型；invalid/lang-mismatch item
  不进入模型但保持输出位置；revision、token limits 和 deterministic GEC options 被传递；三种 chain
  label 组合及现有 flags/metrics 不变。只有这些 parity 通过后才能删除 workspace 实现。

### `_wmt19_model_v2_quality.py`

- 当前 595 行模块同时承担 canonical text inspection、hard/soft policy、跨语言数字与 placeholder
  解析、Bicleaner AI 下载/加载/设备配置/批量推理、三段阈值决策和 filter identity，职责边界过宽。
- `ModelV2Quality._state()` 虽然调用 AnyDataset 的 `TextQuality` 和 `TranslationQuality`，但随后通过
  `metrics["flags"]` 的字符串集合反向解释共享 predicate 内部结论，并再次读取 text、计算 chars、
  placeholder 和 number values。同一 sample 被重复解析，新增或改名一个共享 flag 也可能被本地策略
  静默忽略；共享边界不应是由 workspace 猜测 severity 的字符串日志。
- 本地 `_number_value_pair()` 及其 regex/Decimal/month/scale helper 与 AnyDataset
  `TranslationQuality` 已有 zh-en numeric inspection 高度重复；`_strict_placeholders()`、`_text()` 和
  `_nonspace_len()` 也在复制共享层事实提取。AnyDataset 应公开稳定、不可变的 text/pair inspection，
  返回结构化 facts/findings，例如 valid/lang/chars/control/replacement、normalized exact match、
  placeholder counters、number value counters/unsupported 状态、HTML 和 char ratio；现有 predicate 再由
  同一 inspection 生成兼容 flags。workspace 不导入共享库 `_` 模块，也不再自己维护解析器。
- workspace-local 方案是把当前代码拆成本地 inspection、Bicleaner backend 和 policy 三个私有模块；
  文件会变短，但仍复制共享解析和通用模型适配。推荐方案是扩展 AnyDataset 的 inspection contract，
  并新增可选、延迟加载的 batched Bicleaner AI scorer；它负责 pinned snapshot 加载、package/model
  metadata 校验、TensorFlow device 配置、批量 score 归一化和 OOM 转换。当前 `Bicleaner` scalar
  decision adapter 可消费该 scorer，但不能替代 scorer 本身，也不能让 workspace 退化为逐 pair 推理。
- Bicleaner scorer 是 quality evaluator，不是 sample provider。checkpoint id/revision、package/API
  compatibility 和模型声明的 en-zh 方向由 workspace pinned spec 传给共享 backend；WMT source/target
  反向传入 en-zh checkpoint 的 role mapping 仍由 workspace policy 明确持有。
- 不把整个 model-v2 policy 下沉。经过 100k 审计确认的 hard flags、soft review flags、U+FFFD、短
  exact match、strict placeholder、numeric mismatch、`0.2/0.45` 阈值和 `0.001` margin 都属于已发布
  WMT19 policy；通用的跨规则状态转移则应由 AnyDataset `QualityChain` 负责，model-v2 不再自带一套
  `_decision()` 状态机。
- 已确认扩展 `QualityChain` 的显式 transition contract。前置 outcome/规则分别声明 reject 是
  `final` 还是 `reviewable`，后置规则声明其 accept/review 是否有权把已有 reviewable reject 提升为
  review；final reject 不变，且不存在 reject 直接变 accept 的路径。同一 predicate 需要按 finding
  动态区分时返回 quality-specific outcome，不把 severity 塞进 metrics 字符串。batch chain 对 final
  row 停止后续模型调用，同时保留 rule provenance、transition 和 skipped audit。
- 目标 workspace 模块只组装一个 shared inspection、一个 shared batched scorer 和一份显式 WMT19
  policy，保留紧凑 metrics、factory 及 rule id/version/content id，并移入 `wmt19` 资源族。迁移必须
  继续读取 generation `748c14bc5afa483ebe7ebcdab2a05f68`，不得用新实现重新解释或覆盖旧 decisions。
- parity 测试除现有 label/flag/numeric case 外，还要覆盖结构化 finding 不依赖字符串反解析、hard row
  不送模型、模型方向反转、一次 batch 调用、score shape/range、threshold margin、TensorFlow OOM、
  pinned revision/package metadata，以及旧 metrics 中不包含 source/target 原文的紧凑审计约束。

### `_filtering.py`

- 该模块的 `FilterBinding`、label normalization、`OpenedDatasetFactory` 和 `FilteredFactory` 没有
  workspace/WMT19 语义，只是在三个资源入口中重复声明“按顺序打开若干已发布 decision selection”。
  `DatasetFactory = Callable[[], Any]` 还弱化了 AnyDataset 已有的 map-style/universe 类型边界。
- AnyDataset 已经实现实际 selection algebra：`DecisionView.open()` 遇到上游 `SelectionView` 时会解开
  完整 `DatasetUniverse` 作为当前 predicate coverage，并把新 selection 追加到既有 ordered
  intersection；`SelectionView.select()`、`rebase()`、cost、shuffle、sample identity 和资源关闭也都由
  共享库负责。workspace 循环没有增加新的过滤语义，只补了一个共享库缺失的多 stage 声明入口。
- 这里与 `QualityChain` 是两个层级。`QualityChain` 在一次 predicate 内组合逐 sample 规则和
  accept/review/reject transition，最终只发布一个 decision set；filter/decision pipeline 则组合多个
  独立 `FilterRule` 的已发布 decision set，selection 不进入后续 predicate identity，也不改变派生
  transform 的完整 universe。
- workspace-local 方案是保留当前 97 行 facade；代码可用，但会继续复制 shared label contract、factory
  生命周期和 selection composition。推荐方案是 AnyDataset 提供不可变 `FilterStage(rule, labels)` 和
  `FilterPipeline`（最终命名以共享库为准）：支持 `append()`、绑定 map-style dataset factory、read-only
  `open()`，内部复用 `FilterRule.bind().open()`，并在任一 stage 打开失败时关闭已取得的资源。
- pipeline `open()` 只能读取 committed decisions，缺失时明确失败，不能隐式调用 `produce()` 或旧
  `apply()`。每个 stage 仍对完整 universe 生产 decisions；最终 reader 才应用 ordered intersection。
  空 pipeline 返回无 selection factory，方便 materializer 保持“完整 universe + 可选返回 selection”边界。
- workspace 继续决定 filter 挂在 source、speech 还是 tokenized boundary，并保留 WMT published policy
  的 stage order/labels；不再拥有通用 `FilterBinding`、`FilteredFactory`、`OpenedDatasetFactory` 或重复
  label normalization。`WMT19`、`SpeechSynthesis` 和 `TokenizedView` 应消费同一个 shared pipeline。
- 回归测试覆盖：base factory 每次 open 只构造一次；每个 rule 的 decision coverage 是完整 universe；
  最终结果是 ordered intersection；不同 selection 可复用同一 decision cache；跨一一派生 view 按
  `sample_id` rebase；任一中间 stage 失败会关闭 base/既有 selection；空 pipeline 无额外包装。

### `_tokenization.py`

- `TokenizedView` 是 workspace 对外的 `source.tokenize(...)` 派生资源链，应保留。它只持有逻辑
  source、tokenizer name、可选 canonical root 和 read-time filter pipeline；模型、writer 和打开的
  dataset 生命周期仍只存在于具体操作中。
- 当前模块同时定义了 `AudioTokenizerSpec`、`PinnedAudioTokenizerFactory`、`TokenizationBinding` 和
  `TokenizedView`，把 AnyTrain 静态 codec metadata、AnyDataset provider 适配、materializer 配置以及
  workspace 资源 DSL 混在了一层。其中 `TokenizationBinding` 的字段几乎就是
  `ViewMaterializer` 的静态构造参数加 dataset/provider/selection factory，并没有 tokenizer 专属语义。
- 已确认存在真实的跨仓库契约断裂。AnyTrain `AudioCodeSpec` 已经使用
  `streams: tuple[AudioCodeStreamSpec, ...]`，每个 stream 持有 `name`、`vocab_size` 以及互斥的
  `frame_rate`/`fixed_units`；workspace `_audio_tokenizer_spec()` 和 AnyDataset
  `AudioTokenizerProvider` 仍读取不存在的 `names`、`vocab_sizes`、`frame_rates`。真实
  `audio_spec("longcat")` 会在 provider 构造前报 `AttributeError`，而现有 focused tests 因全部使用
  旧扁平 `_Spec` fake 仍然通过。
- 不在 AnyTrain 上补回扁平 compatibility properties。该表示无法表达 BiCodec `global` stream 的
  `fixed_units=32`，也会让新旧契约继续并存。workspace-local 方案只能包装 tokenizer、伪造旧 spec；
  虽然改动小，但 AnyDataset 对其他调用方仍然损坏，并继续复制结构和校验。
- 已确认采用共享库方案：AnyDataset `AudioTokenizerProvider` 直接消费结构化 `streams`，按每个 stream
  的 vocabulary/timing contract 校验输出，并根据显式 `AudioView` 组装 canonical payload；不能再仅靠
  `("semantic", "global")` 等名字猜测 payload 形状。provider 构造时必须验证 tokenizer stream layout
  与目标 `AudioView` 相容，避免互相矛盾的 output/spec 延迟到 store 写入才失败。
- 通用、冻结、可 pickle、延迟加载的 pinned audio-tokenizer descriptor/factory 应位于 AnyDataset
  provider integration 边界。它负责比较 AnyTrain registry identity 和结构化 code spec、加载 tokenizer
  并包装 `AudioTokenizerProvider`；构造和 `provider_id` 读取不得导入 AnyTrain 或加载模型。workspace
  `_audio_tokenizers.py` 只声明 LongCat/BiCodec/GLM4 的固定 preset、artifact、revision、implementation
  version、canonical output 和既有 identity compatibility。
- AnyDataset store 层另提供通用的不可变 `MaterializedViewBinding`（最终命名以共享库为准），持有
  materializer 静态 contract 与 dataset/provider/selection factories，并统一 read-only `open()`、
  `status()` 和显式 `produce()`。它不是 tokenizer registry，也不拥有 workspace path policy。
  `TokenizationBinding` 删除后，`TokenizedView` 仅负责从 source 取得该 binding 并委托操作。
- workspace 继续拥有 output/staging root、split、dataset id、source/input identity、schema、selection、
  custom-root staging 隔离和 execution defaults。`FilterPipeline` 仍只投影 materialized complete universe，
  不进入 tokenizer transform identity，也不限制 producer coverage。
- 迁移不得改变现有 `audio-tokenizer-v1:*` provider id 或已发布 store 的 output/input identity。结构化
  spec 可以加强运行时 drift validation，但既有 v1 identity payload 必须字节兼容；需要让
  `fixed_units` 等新字段进入 semantic hash 时发布 v2 identity，并显式迁移，不能把旧 store 静默解释为
  新 contract。
- 回归测试必须至少使用一组真实 AnyTrain `AudioCodeSpec`，覆盖 frame、semantic/acoustic 和
  semantic/global 三类结构、`fixed_units`、错误 output/spec binding、registry drift、provider lazy load、
  pickle/spawn、旧 provider id 稳定，以及 ready-store load/status 不导入 AnyTrain、不构造 provider。

### `datasets/_audio_tokenizers.py`

- 该职责不应删除或并入 WMT19。Common Voice、WMT19 synthesis、translation speech 和 Qwen speaker
  grid 都消费同一批已验证 tokenizer；它的合理职责是 workspace-wide allowlist，而不是重新实现
  AnyTrain 或 AnyDataset 的全局 registry。为避免与根级 BPE artifact resolver `_audio_tokenizers.py`
  同名，目标迁移为语义明确的根级私有模块 `_audio_tokenizer_bindings.py`（最终文件名可随实现调整）。
- 三层同名 lookup 表达不同事实，不能为了减少字典数量而合并。AnyTrain registry 声明 backend
  capability、模型 identity 和 `AudioCodeSpec`；AnyDataset provider registry 声明 tokenizer name 到
  canonical `AudioView`/adapter contract 的绑定；workspace allowlist 声明哪些 shared binding 已完成
  当前资源入口的验证并允许生产。AnyTrain 支持一个 backend 不代表 workspace 已经发布对应 store。
- AnyDataset 当前 `types.item._CODEC_AUDIO_VIEWS` 属于 provider integration policy，按其已确认的模块
  cleanup 移到 provider 边界并改用 audio-tokenizer 术语。内置 binding 必须确定性可用；扩展注册只允许
  显式 startup-time 操作，拒绝重复 name，不存 loaded model，并在创建 worker 前解析成冻结、可 pickle
  的具体 binding。workspace worker 不依赖父进程内可变 registry 状态。
- AnyDataset 现有 `BiCodecProvider`、`LongCatProvider`、`GLM4Provider` 与通用
  `AudioTokenizerProvider`/factory 重复模型加载和 output 绑定。共享 registry 完成后，它们只作为兼容
  薄入口委托同一 binding，后续按公开 API 兼容策略决定是否移除；不继续各自演进推理逻辑。
- workspace 保留 BiCodec、GLM4、LongCat 的 expected artifact/revision/structured spec、允许列表和
  published identity drift gate，但不再持有 adapter hash 算法、AnyTrain loader 或 canonical output
  mapping。Qwen `Tokenizer` enum 继续表示已经准备的 speaker-grid sibling stores；它不是全局 provider
  capability enum，不能因 AnyTrain 新增 DAC 等 backend 而自动扩展。
- provider semantic identity 由共享层稳定组合 AnyTrain backend identity、结构化 code spec、AnyDataset
  adapter contract 和 canonical `AudioView`。workspace 固定并核验结果；dataset、filter、sample、device、
  cache 和绝对路径仍不得进入。当前需要保持的完整 v1 identity 是：BiCodec
  `audio-tokenizer-v1:bf8d62dd2a2b986c1a993adea2f33991186f5e3c5804080c010c54314322a224`、
  GLM4 `audio-tokenizer-v1:87beb6a619005ca8d982744355b30f1c71703b47fec3d7c73dfd07432553a4c6`、
  LongCat `audio-tokenizer-v1:f15d0c9a6632329845554b77a84c633d752121930e6888565e50087c3f9f9bd7`。
- 历史 Common Voice LongCat catalog 的 `audio-tokenizer-v1:93fb...` 已被当前 contract 明确拒绝，
  不是本轮恢复兼容的对象。共享类搬迁必须保持上述当前 identity，不因 Python 类路径、模块重命名或
  structured spec 内部表示变化而换 hash。
- GLM4 当前同时把 `+anytrain-batched-chunked-v1` 放进 backend revision，又由 workspace 追加
  `anytrain-glm4-chunked-padded-batch-v2` implementation id，说明 inference implementation identity
  还未完全归位。目标是由 AnyTrain backend identity 完整描述会改变 token output 的实现，AnyDataset
  adapter identity 只描述 canonical packaging；既有 v1 hash 暂时保留 legacy implementation field，
  新 identity version 再删除重复来源，不就地重算。
- tokenizer implementation 不按 location/device 隐式替换。任何会改变 token output 的实现变化必须
  显式更新 binding，并发布新 identity。`AudioCodec` 只表示同一 backend 的 tokenizer + detokenizer
  组合，不增加 workspace registry。
- 测试从“直接 import 三个大写常量并比较字段”转向行为契约：workspace allowlist 精确包含已支持
  names，返回的 binding 具有固定 output/provider id，unknown name 明确失败，构造和 ready-store read
  不导入 AnyTrain，produce 才校验共享 registry drift。常量仍可作为私有不可变声明存在，不需要为
  隐藏 86 行配置机械拆文件。

### Audio BPE artifact modules

- 根级 `_audio_tokenizers.py` 实际只把 LongCat BPE 参数转成 artifact 路径，不解析或加载 audio
  tokenizer；其 `_CODECS` 也只是单个已发布 BPE artifact 的 allowlist。该模块删除，不改名保留，避免
  与真正的 workspace audio-tokenizer binding 混淆。observer 和普通调用方改用同一个逻辑 artifact。
- 根级公开 `audio_tokenizers.py` 同样删除。它返回的是对离散 audio-tokenizer frame sequence 做二次编码的
  AnyTrain `CodecBPE`，并不是 audio tokenizer backend。dataset 侧 tokenizer 选择继续由
  `source.tokenize("longcat")` 表达，直接 backend capability 由 AnyTrain 持有；不建立第二个 workspace
  公开 registry，也不保留 `audio_tokenizers.bpe()` 同义入口。
- `_codec_bpe_artifact.py` 和 `codec_bpe.py` 收敛为二级公开模块 `zhuyin.tokenizers.audio_bpe`，核心是
  frozen `Artifact`。默认构造表示当前 published LongCat semantic 100k artifact；字段使用 `tokenizer` 和
  `stream`，不用 `codec` 代指只参与 encode 的 backend。`codebook_sizes` 由 pinned tokenizer stream
  contract 推导并校验，不再是调用方可任意指定的选择参数。
- `Artifact` 持有 tokenizer、stream、vocab size、minimum frequency、maximum token length 和 sample limit，
  提供 `path(root=...)` 与 `load(root=...)`。前者只从自身字段生成已知物理路径，不接受任意 relative
  artifact 片段；后者先校验 versioned workspace manifest，包括 state format、固定相对路径、字节数和
  SHA-256，再延迟导入 AnyTrain `CodecBPE`，并核验 state 的 codebook sizes 与 actual vocabulary。
  `requested_vocab_size` 与加载后的 `actual_vocab_size` 明确区分，因为完整 alphabet
  可能让实际 vocabulary 大于 trainer 请求值。
- AnyTrain `codec_bpe.json` 只保存 codebook sizes、tokens 和 merges，不能证明 source tokenizer revision、
  stream、语料 lineage 或 trainer 参数。workspace manifest 必须 versioned，并明确 tokenizer identity、
  stream、codebook sizes、source dataset identity/lineage、requested trainer parameters 和 actual vocabulary。
  现有 `meta.json` 经显式 metadata migration 达到该契约后才能切换 loader；运行时不从目录名猜字段，也不
  为缺失 manifest 提供 fallback。
- `CONFIGS` 是 asset catalog 的发布选择，不是 BPE 领域常量，移到显式 catalog 装配处；
  `DEFAULT_CONFIG`、`DEFAULT_ARTIFACT`、`artifact_name()`、`artifact_path()`、`codec_bpe_path()` 和
  `codec_bpe(path)` 均删除。训练 workflow 构造同一个 `Artifact` 取得发布路径并写入同一 manifest，
  observer 分别调用其 `path()`/`load()`；外部 schema-v1 asset path
  `audio_tokenizers/longcat/bpe/<parameter>` 保持不变。
- 当前 LongCat `longcat/<parameters>` 和 BiCodec `bicodec/semantic/<parameters>` 物理路径保持不变；未来
  不同 source lineage 必须发布独立 revision/path，不能覆盖同参数目录。BPE root 环境变量改为
  `AUDIO_BPE_HOME`，解析优先级是显式 root > `AUDIO_BPE_HOME` > `static_home() / "bpe"`；`jobs/env.sh`
  统一将其默认到 `${STATIC_HOME}/bpe`。旧 `BPE_CACHE_DIR` 不作为 fallback，只在单独设置旧变量时给出
  明确迁移错误。
- 回归测试覆盖默认 artifact 可构造、LongCat/BiCodec legacy physical path 保持、stream/codebook binding、
  manifest schema/source/trainer drift、state format/path/bytes/SHA-256 drift、requested/actual vocab 区分、
  延迟 AnyTrain import、显式 root/env/default root 优先级、空环境变量和旧变量迁移错误，以及 observer
  asset path 与 schema-v1 不变。

### `covost2.py`

- 公开入口收敛为 frozen `CoVoST2(...).load()`，只持有 split、source/target language 和 pinned revision；
  不为当前不存在的 filter/tokenizer 链增加占位 API，也不接入 location/device implementation registry。
- CoVoST 2 的正式 language directions、upstream config alias、split 和 canonical S2TT row mapping 属于
  AnyDataset dataset preset。workspace 只固定当前可自动加载的 distribution mirror、revision 和默认
  `zh-CN -> en` validation 入口，并继续隐藏 Hub repository/config/cache layout。
- 删除公开 `**load_options`。调用方不能用 `config_name`、`data_files`、streaming 或 cache 参数改变同一
  逻辑入口的物理语义；endpoint、credential、download policy 和 source cache 仍由环境与
  `ANYDATASET_HOME` 控制。revision 保留为显式 semantic override。
- 正式方向必须显式列举，不做语言笛卡尔积；`zh`/`zh-CN` 和 `sv`/`sv-SE` 等 config alias 由 preset
  规范化。当前 `Lang` 无法表达的上游语言明确失败，不降级为 `Lang.UND`。
- AnyDataset canonical waveform row mapping 在 decode 边界统一写入有限正数 `AudioMeta.DURATION`；
  workspace 不重复计算。`load()` 仍只构造 lazy dataset，首次样本访问才允许下载。
- 回归测试覆盖默认/反向方向、非法方向、pinned revision、lazy first access、canonical S2TT sample 和
  waveform duration。`docs/datasets/covost2.md` 与代码迁移同批更新，不提前发布尚不可用的新示例。

### `libritts.py`

- 公开入口收敛为 frozen `LibriTTS(...).load()`，只持有官方逻辑 split 和 pinned revision；不接入
  location/device implementation registry。
- LibriTTS 官方 split 到 mirror split/config 的映射和 canonical TTS row mapping 下沉 AnyDataset preset。
  workspace 只固定 mirror、revision 和默认 `dev-clean`，继续隐藏 repo、config 和 cache layout。
- 与 CoVoST 2 一样删除公开 `**load_options`，但不抽取 workspace `HFDatasetBase`：二者只共享
  AnyDataset 的 HF source、row mapping 和 waveform metadata 能力，各自保留数据集语义。
- canonical sample 继续只包含 default waveform、speaker id、normalized text 和 `Lang.EN`；original text、
  chapter id、物理文件名和 mirror row id 不进入稳定返回契约。waveform mapping 自动保留真实 duration。
- 回归测试覆盖全部官方 split 映射、默认 revision、lazy first access、canonical sample 和 duration。
  `docs/datasets/libritts.md` 与代码迁移同批更新。

### `online.py`

- 该模块没有 workspace 专属语义。`max_duration()` 只读取 canonical `AudioMeta.DURATION`，
  `reject_replace()` 只转发 AnyDataset `RejectReplaceDataset`；共享能力落地后删除整个模块。
- AnyDataset 提供 frozen、可 pickle 的 `MaxAudioDuration`（或等价 factory）和 `all_of(...)` predicate
  composition，统一复用现有 filter label normalization。`roles=None` 检查样本中全部 audio item；调用方
  需要固定 source/target 时显式传 roles。
- duration limit 和 metadata 都必须是有限正数；指定 audio、duration 缺失、类型错误、NaN、无穷或非正值
  直接失败。在线 reject-replace 仍只服务低 reject-rate CPU safety net，高拒绝率进入 committed
  `FilterPipeline`。
- workspace-local 保留两个 closure 的方案会继续复制 label 语义，并在 spawn worker 下不可可靠 pickle，
  已确认不采用。测试迁入 AnyDataset 并覆盖 multi-role/all-audio、非法 duration、label composition、pickle
  和 lookahead。

### `common_voice.py`

- `CommonVoice` 是正确的 workspace 资源入口，应保留 `CommonVoice(root=..., language=..., split=...).filter(...).tokenize(...)`
  链。它拥有默认物理 root、source resource 参数、Common Voice 逻辑 identity 和派生 token-store
  binding，不拥有 TSV/audio 解析、filter algebra、provider 加载或 materializer 生命周期。
- 当前 `filter()` 使用单个 `filter_rule`/`filter_labels` 字段并通过 `replace()` 覆盖旧值；连续
  `.filter(first).filter(second)` 会静默丢失 first，与文档所述 ordered selection intersection 不一致。
  这是行为问题，不只是结构问题。目标改为持有 shared `FilterPipeline` 并在每次 `filter()` append；
  `load()` 和 tokenized `selection_factory` 消费同一 pipeline，producer 仍覆盖完整 raw universe。
- `_filter_labels()` 和 `_CommonVoiceResourceFactory` 没有 Common Voice 语义，随 shared pipeline 删除。
  派生 tokenization 要求 pipeline 中每个 rule 都有显式 version/content id；raw read 是否允许临时 rule
  仍由 filter API 决定，不能把该限制错误地施加到所有 `CommonVoice.load()`。
- `_Root`/`_language_from_root()` 重复解释 `cv-corpus-*` 和 language-root 布局。AnyDataset Common Voice
  preset 已经原生接受 dataset root、corpus root 和 language root，并负责 version/language 推断与冲突
  校验；workspace 只保留 `dataset_root()` 的环境/default path 解析，把该结果原样交给 preset。
- 本地 split allowlist 可保留为无 I/O 的入口 fail-fast。`_CommonVoiceFactory` 也应保留：它冻结 workspace
  source 参数并为 materializer/worker 提供可 pickle factory。AnyDataset preset 继续拥有 sample parsing、
  waveform decode/resample、speaker labels 和 language normalization。
- tokenization source factory 需要按 tokenizer 的输入 sample rate 打开 waveform，而普通 `load()` 默认
  保持 file view；该差异正确。sample rate 从 shared audio-tokenizer binding 的公开 contract 获取，
  不再读取 workspace descriptor 的内部扁平 spec。
- `_keep_schema()` 和 `_schema(output)` 保留在资源层。保留 default text/lang、speaker id/labels 并用
  tokenizer output 替换 waveform 是 Common Voice 派生 store 的具体契约，不应塞进通用 materializer。
- Common Voice logical `input_id` 不能直接改用 AnyDataset `Spec.id`：后者包含物理 path，而当前资源承诺
  同一 corpus 移动目录后仍保持 identity。workspace 继续决定 payload：source schema revision、corpus
  version、split 和 ordered languages；它可以从已解析 preset `spec` 读取这些事实，但不反向依赖私有
  parser 或临时文件布局。
- 已确认由 workspace 私有 `_identity.semantic_id(prefix, payload)` 统一 canonical JSON、SHA-256、
  `sort_keys=True`、`ensure_ascii=True`、紧凑 separators 和 `allow_nan=False`。各资源模块只保留
  prefix/payload schema，不公开通用 identity API，也不把该 helper 下沉到 AnyDataset。迁移必须用
  parity test 保持当前 `common-voice-v1:*`、TTS 和 tokenizer identities，不得因为 helper 收敛而换 hash。
- 测试应增加两级/三级 filter append、stage order、完整 universe decision coverage、selection-only
  projection 和中间 open 失败资源关闭；source root/corpus root/language root 都应直接走 AnyDataset
  preset。现有 focused tests 全绿但未覆盖连续两次 `.filter()`，不能作为当前单-rule 行为正确的证据。

### `scripts/common_voice/tokenizer_view.py`

- 该模块作为 Common Voice tokenizer status/produce 的唯一真实 workflow 入口是合理的，应留在
  `scripts/common_voice/`。它只负责 CLI、构造 `CommonVoice().tokenize(...)`、转交 execution options 和
  输出报告，不直接拼 store contract、实例化 provider 或操作 manifest 内部结构。
- 当前 `produce()` 丢弃 `view.produce()` 返回的 `MaterializationStatus`，随后再次调用 `view.status()`。
  这会重复解析 source identity/打开状态，并可能在并发 producer 下报告另一个时刻。应直接使用 produce
  返回值；status 子命令仍只调用 read-only `status()`，cache miss 不得触发生产。
- 单个 `TokenizerViewConfig` 同时持有 command、view 参数和全部 produce 参数，导致 status 路径依赖大量
  `getattr(args, ..., default)` 构造无意义字段。目标分开不可变 view config 与 produce-only options，或用
  等价的 typed command union；不为少量 CLI forwarding 建立新的业务 service 层。
- `--device` 和 `--devices` 暂时都保留：前者已有 job/documentation 调用，后者表达多设备 producer。
  内部统一为 `device: str | tuple[str, ...]` 并传给 shared view；默认 `auto`。移除旧 alias 要经过调用方
  搜索和文档迁移，不能只因字段改单复数而破坏 wrapper。
- `_load_costs()` 留在 workflow，因为 JSON sidecar 是 Common Voice CLI 输入格式，不是 materializer
  领域契约。正整数、非空和文件解析在入口校验；长度与 source universe 对齐仍由实际 materializer
  负责，错误不在脚本静默修补。
- 不抽取通用 argparse helper。现有 WMT filter、translation speech、speaker grid 和 Common Voice
  producer 的 device shape、循环、默认 batch、cost 和状态语义不同；共享若干 flag 拼装不能形成稳定
  抽象，反而会隐藏 workflow 差异。
- 多个 workflow 都在把 `MaterializationStatus.output_dir: Path` 手工转成 JSON。已确认由 AnyDataset
  `MaterializationStatus` 提供稳定 `to_dict()`（最终命名以共享库为准），返回 JSON-compatible path、
  expected/completed/pending/sealed 字段；workspace summary 只追加 tokenizer/split 等业务上下文，并
  删除本地 `_json_value()`/`asdict()`。该方法不读取新状态，也不改变 materialization 行为。
- 回归测试覆盖：status 不构造 provider；produce 只调用一次 materializer 并直接报告其返回 status；
  single/multi/auto device 保持类型；cost sidecar 错误清晰；JSON status schema 跨 Common Voice 与 WMT
  workflow 一致。测试不再通过 monkeypatch 私有 materializer 来重复断言整个 shared constructor。

### `scripts/common_voice/bicodec_costs.py`

- 持久化 header scan 的需求成立。音频 header 扫描虽不加载 tokenizer model，但对百万级 source 仍是昂贵
  I/O；把结果跨多次 producer invocation 复用，比每次传 callable 后依赖进程内 cache 更合适。该制品是
  batching planner 的保守 cost，不是 materialized token length，也不能作为输出正确性的证据。
- 当前模块名和 `_semantic_length()` 把 workflow 错误绑定到 BiCodec；GLM4 已验证需要同一套
  header-derived cost workflow，只是估算公式不同。目标改为 workspace-owned
  `audio_tokenizer_costs.py`：Common Voice source 解析、CLI、进度、原子发布和制品位置留在本层，
  tokenizer-specific length math 不留在 workspace。
- BiCodec 的 Wav2Vec2 convolution/downsampling contract 和 GLM4 的 convolution/pooling contract 属于
  tokenizer backend。AnyTrain 应为 pinned backend 暴露轻量、model-free 且带 identity/version 的 planning
  estimator；workspace 只向它传 source frame count/rate。不能继续复制卷积 kernel/stride，也不能仅按
  `AudioCodeSpec.streams[*].frame_rate` 四舍五入，因为 BiCodec receptive field 与 GLM4 padding 会改变边界值。
- `_audio_path()` 直接读取 AnyDataset Common Voice preset 的 `__anydataset_root__` 私有 raw-row 字段，违反
  ownership。workflow 应从公开 canonical sample 的 `AudioView.FILE` 取路径；若 header scan 的性能证明
  canonical parsing 不够，再为 AnyDataset 设计公开的 file-cost projection，不能把 preset 私有字段提升为
  workspace contract。
- 当前 bare JSON integer array 只有位置耦合，没有 source、顺序或 estimator identity；同长度的另一个 split
  会被静默接受。新 sidecar 至少包含 schema version、Common Voice logical source identity、ordered-row
  identity digest、sample count、AnyTrain estimator identity 和 costs。consumer 在 materializer 启动前严格
  验证这些字段；旧数组只作为显式 legacy 输入迁移，不能继续生成。
- 暂不把持久化 cost artifact/cache 下沉 AnyDataset。AnyDataset 已正确拥有 sequence/callable cost 的
  batching contract；当前持久化发布只有 Common Voice 一个资源族，跨 BiCodec/GLM4 复用只证明 estimator
  可替换，不证明 artifact catalog 是跨数据集抽象。出现第二个非 Common Voice workflow 后，再以 logical
  universe + ordered row identity + cost-function identity 为键评估共享 catalog。
- 回归测试覆盖：BiCodec/GLM4 estimator boundary parity；workflow 只消费公开 `AudioView.FILE`；sidecar 对
  source、row order、sample count 或 estimator 任一不一致都 fail-fast；原子替换失败不破坏已有 artifact；
  producer 接受新 sidecar 后得到与直接 costs sequence 相同的 batch planning。

### `scripts/anydataset_store/bicodec_global.py`

- 该模块应保留在 workspace 的 `scripts/anydataset_store/`。`semantic/acoustic` 到
  `semantic/global` 是 BiCodec payload 修补，复制 Qwen speaker-grid manifest、丢弃 snapshot-bound
  selection 又是 workspace 资产策略；它们不是 AnyDataset 的通用 store-schema version migration。
- 不新增通用 `StoreMigration` 或 callback-heavy writer。AnyDataset 已经提供 `StoreDataset`、
  `DatasetWriter`、稳定 sample identity hook 和原子目录写入；当前只有这一处完整 payload rewrite，外层 staging
  主要是为了在最终发布前追加并验证 workspace sidecar，尚不足以形成新的共享框架。
- 当前 `_samples()` 返回普通 generator，丢失源 dataset 的 `sample_id(index)` capability。只有原 sample id
  恰好也是相同 `dataset_id + dense index` 默认格式时，现有测试才会碰巧通过；继承上游 lineage 的派生 store
  会被静默换 id。迁移应使用一一映射的 map-style adapter，转发 `__len__`、`sample_id()` 和资源关闭，并只在
  `__getitem__` 改写 payload。
- BiCodec payload legacy 与 AnyDataset store-schema legacy 是两件事。不能继续用
  `legacy_policy="allow"` 读取无 provenance store，再用 `dataset_id` 猜 `input_id`。正常路径只接受当前 store
  schema；确需迁移无 provenance store 时，必须先通过显式 migration/参数补齐可审计 identity。
- `provider_id` 描述最终 AnyTrain backend + AnyDataset adapter，不描述运行过哪个迁移脚本。当前拼出的
  `bicodec-semantic-global-v1:<old-provider>` 不能被 canonical binding 识别。迁移应验证源 backend 与目标
  BiCodec contract 等价，保留 `input_id` 和适用的 `output_id`，并写入 workspace allowlist 给出的当前
  canonical BiCodec provider id；无法证明等价时直接拒绝。迁移名称只进入 summary/audit。
- speaker-grid manifest 的稳定读取 contract 与 workflow 写入 helper 应按 `_qwen_tts_resource.py` 已确认的
  边界收敛：WMT19 facade 只暴露逻辑 grid 入口；共享的内部 manifest schema 放在私有 workspace 模块，
  函数名不再作为公共 dataset API。迁移复制并重新验证已知 grid sidecar，继续明确不复制 `.selections`。
- 除 canonical store 文件和已声明的 speaker-grid sidecar 外，其他附加 artifact 不能静默消失。迁移启动时
  应列出并拒绝未知 sidecar，或要求调用方显式声明 drop policy；summary 必须完整记录 copied/dropped 集合。
- 回归测试增加：非默认 inherited sample id 逐行保持；v2/缺失 provenance 不被猜测；目标 provenance 与
  canonical BiCodec binding 完全一致；未知 sidecar fail-fast；任一样本或 sidecar 校验失败均不发布 output；
  原 source store 字节保持不变。

### `scripts/anydataset_store/audio_duration.py`

- `AudioMeta.DURATION` 是 AnyDataset canonical item metadata，但具体 workspace 资产从哪个 source 回填
  duration 是资源策略。模块可以保留为 store 选择、CLI、dry-run 和 audit workflow；直接读写
  `anydataset.store.manifest.*`、备份、原子替换和结构验证不应继续由 workspace 实现。
- 当前模块与 `scripts/wmt19/qwen_tts/migrate_speaker_grid_lang.py` 都在重复同一套 metadata-only store
  mutation：扫描 sample manifest、选择 item、merge/overwrite metadata、保持 sample id/index/ref、备份、
  原子替换并重新验证。两个独立业务 workflow 已证明这是共享 store 能力，不再新增 workspace
  `_metadata.py` 封装私有 AnyDataset 路径。
- 已确认推荐直接在 AnyDataset 增加公共、事务化的 item-metadata patch primitive。它接受有序 patch
  stream，在临时 manifest 上验证 sample count、sample id、index、item refs 和 JSON metadata 后一次替换；
  失败时原 manifest 保持不变，并返回 updated/skipped/mismatched 等稳定 summary。它不理解 duration、lang
  或 Qwen grid 语义，也不允许改 payload/view manifest。
- `AudioMeta.DURATION` 应表示真实音频时间，而不是 batching/token planning proxy。新 waveform/file source
  在 decode/header 边界计算有限正秒数；view materializer 已经保留同一 `AudioItem.meta`，workspace 的
  tokenizer output schema 应明确保留 duration，避免生产后再补丁。
- 旧 tokenizer store 优先按稳定 `sample_id` 从对应 waveform/source store rebase duration；禁止仅按 dense
  position 假定两个 store 对齐。source identity、sample count 和逐行 sample id 必须全部验证，缺少可证明
  对齐的 source 时 fail-fast。
- 默认删除 codec-unit 推算模式和 workspace `CODEC_FRAME_RATES`。`unit_count / nominal frame_rate` 会把
  receptive-field、padding 或裁剪差异写成貌似精确的 source duration；它还错误假定 LongCat 是二维 Tensor，
  而真实 contract 是 `semantic/acoustic` mapping。AnyTrain 的 stream rates 和 planning estimator 继续服务
  token/cost 规划，不冒充 `AudioMeta.DURATION`。
- workspace-local 备选方案是在 `scripts/anydataset_store/_metadata.py` 共享当前私有 manifest 写法，但它会
  固化 AnyDataset 磁盘布局并重复事务不变量，已确认不采用。AnyDataset shared API 完成前，现有迁移脚本
  不再扩展更多 metadata 类型。
- 回归测试覆盖真实 waveform/file duration、source-to-token sample-id rebase、乱序/缺行/identity mismatch
  fail-fast、patch 失败保留原 manifest，以及真实 LongCat structured payload 不再走扁平 Tensor 假 contract。

### `scripts/anydataset_store/longcat_view.py`

- 已确认删除该模块，而不是继续泛化。仓库及同级工程没有生产、job、文档或代码调用方；唯一测试只覆盖
  argparse、path resolve 和一份手写 schema，没有执行 materialization 或 identity 验证。
- Git 历史表明它来自已删除的 WMT19 prepared-store codec sidecar workflow。删除旧 workflow 时仅把已经
  删除的 `LongCatFactory` 换成当前 `audio_tokenizer("longcat")` 以维持 import，并未形成新的逻辑资源。
  这与“历史 prepared-store loader/workflow 不再恢复”的现行约束冲突。
- `flat_text_schema()` 强制 `Role.DEFAULT`、`TextView.SPEAKERS`、`SOURCE_INDEX` 和 `LANG`，实际是旧 Qwen
  flat speaker-grid contract，不是模块文档声称的任意 prepared audio store。把文件放在
  `anydataset_store/` 并不能使该业务 schema 变通用。
- `input_id=f"store-longcat-{input_dir.name}-{split}"` 只看 basename，存在不同 source 碰撞；
  `provider_id="longcat"` 不是当前 canonical `audio-tokenizer-v1:*` identity；ready shortcut 只检查 store
  可读，不校验 input/provider/output provenance。继续修补会重新实现已经由 tokenization binding 负责的契约。
- 正式入口已经覆盖真实需求：Common Voice 使用 `CommonVoice().tokenize("longcat")`，WMT19 source-owned
  speech 使用 `WMT19().synthesize(...).tokenize("longcat")`，Qwen grid 使用自己的 tokenizer workflow。
  将来若出现任意 store 的真实逻辑资源，应先声明 stable source/schema identity 并组合共享
  `MaterializedViewBinding`，不能复活无语义的 path-to-path CLI。
- 实现时一并删除 `tests/test_anydataset_store_longcat_view.py` 和 `docs/structure.md` 条目，不保留 import/CLI
  alias。共享能力仍由 AnyDataset materializer、audio-tokenizer binding 和 workspace resource chain 提供，
  本项不修改 third-party API。

### `assets.py`

- 该模块只声明 source-owned atomic materialized resources，不再同时负责观察报告。公开类型改用语义明确的
  `MaterializedAssetCatalog`/`RegisteredMaterializedAsset`；`AssetObservation` 及
  empty/generating/completed 状态推导移到 observer，避免与 `ObserverCatalog` 形成两个同名 registry。
- 删除依赖 import side effect 的 `@asset` 全局注册。translation、translation speech 等资源模块提供不可变
  declaration，由一个明确 builtin catalog 确定性装配；查询结果不能依赖调用前碰巧 import 过哪些模块，
  也不在运行时扫描 package。
- catalog 只保存 logical family、variants 和 factory，不成为 backend bind/service locator。factory 直接
  使用资源声明的 pinned implementation；read-only `status()` 不解析设备或加载 provider。
- family 按路径 segment 严格校验；variant 参数按 factory signature 顺序 canonicalize，只允许有限 JSON
  scalar。同一 mapping 即使插入顺序不同也必须判定为同一 identity；同 family 参数 schema 必须一致。
- registered resource 直接返回 AnyDataset `MaterializationStatus`；JSON/status state 转换由 observer 完成，
  source catalog 不复制 report schema。catalog 装配后保持不可变和声明顺序稳定。
- 回归测试覆盖 fresh-process/import-order completeness、duplicate/reordered identity、非法参数、固定 builtin
  顺序，以及 status 不导入模型或设备 runtime。

### `scripts/assets/observe.py`

- asset observer 应保留在 workspace。它拥有 workspace 逻辑资源名、location/environment roots、Qwen grid
  选择和 Observatory subprocess IPC；base64 WAV、15 秒/5 MiB 上限也是展示策略，不属于 AnyDataset
  canonical sample 或 AnyTrain runtime。
- 当前 `zhuyin.assets.AssetRegistry` 只登记独立 materialized resource，脚本内同名 `AssetRegistry` 则维护
  raw/materialized/tokenizer 的观察路径树。二者不应粗暴合成一个巨型 registry，但必须改名并建立单向
  关系：source 层 `MaterializedAssetCatalog` 声明原子资源 variants/status，script 层
  `ObserverCatalog` 显式适配这些 registration 与 raw dataset/BPE probe。catalog 完整性不能依赖恰好先
  import `zhuyin.datasets.wmt19` 所触发的 decorator 副作用。
- 1625 行文件同时承担 catalog、observe orchestration、dataset-specific adapters、browser selection 和
  preview serialization。按稳定契约拆为 `_catalog.py`（path/probe/materialized adapter）、`_datasets.py`
  （Common Voice/WMT19/Qwen implementations）、`_preview.py`（selector/field/audio codec）与薄
  `observe.py`（public functions、CLI、schema-v1 report）；不为每个小函数或每个资产各建文件。
- `AssetProbe`/`AssetBrowser` 从位置敏感的 NamedTuple 改为具名 frozen dataclass 或等价严格类型；observe、
  preview、selector、field 和 media report 使用 TypedDict/稳定 converter，不继续由任意
  `dict[str, object]` 隐式定义跨进程 schema。
- Observatory 当前通过 `python -m scripts.assets.observe` 和 `... preview` 调用，并严格解析 asset path、
  selector、media 以及 preview schema version 1。重构必须保持 CLI、JSON keys、asset DFS order、path 和
  schema version 逐字兼容；先建立 golden/parity tests，再迁移内部模块，不要求 Observatory import
  workspace Python 类型。
- `_observe_asset()` 打开 dataset/grid 后没有 `finally close()`；Common Voice/Qwen/WMT preview/describe
  也各自泄漏资源。统一的 opened-resource helper 必须在 inspect/sample/descriptor/preview 成功或失败后
  关闭所有支持 `close()` 的对象，同时不吞掉主异常；批量观察的文件描述符不得随 asset 数增长。
- `resolve` 保持纯解析/status，不调用真实 sample loader。当前 `_resolve_wmt19()` 为取得 spec 调用了
  `_load_wmt19()`，应改读已确认的资源 `WMT19.spec`；materialized resolve 也只构造一次 resource 并调用
  read-only `status()`，不重复 build。
- `_validate_tokenizer_preview()` 当前把所有非 LongCat view 当作 BiCodec semantic/global mapping，导致
  Qwen GLM4 的 canonical `[frame, codebook]` Tensor preview 必然失败。preview 只验证所选 `AudioView`
  存在并按真实 canonical value 展开；若需要深层 view 校验则复用 AnyDataset 公开 contract，不能维护一份
  不完整 tokenizer if/else。
- 通用 sample summary、selector validation 和 bounded media 目前只有 observer/Observatory 这一条 IPC
  消费链，留在 `scripts/assets/_preview.py`，不新增 AnyDataset UI/report API。可直接复用的 canonical file
  decode/helper 优先调用 AnyDataset morphology，展示字段与 base64 编码仍由 workspace 持有。
- 回归测试增加 close spy（observe/describe/preview/exception）、resolve 零 loader、GLM4 Tensor preview、
  import-order-independent catalog completeness，以及 refactor 前后 observe/preview JSON golden parity。

### `scripts/wmt19/filter.py`

- 该模块应保留为 WMT19 published filter 的生产 workflow，但只负责 CLI、execution options、调用完整
  policy pipeline 以及写入 WMT-specific report；它不应解释 policy 内部由哪些 stage 组成。
- 当前脚本和 `wmt19.load()` 分别手写 `MODEL_V1 = lightweight -> model_v1`，并通过
  `light.dataset.dataset_factory` 把前一级内部 factory 交给后一级。这既重复 policy，又让 workflow
  依赖 `FilterApplyResult` 的实现细节。目标是从 workspace-private policy registry 取得完整
  `FilterPipeline`，由 shared pipeline 负责 stage binding、完整 universe decision coverage、selection
  composition 和全部资源生命周期。
- 当前 summary 中名为 `model_v1` 的结果实际只统计 model child，lightweight reject 另列；`_audit()`
  也只遍历最后一级 metrics。因此它们不能表达原始 universe 上最终 policy 的 label/count。pipeline
  producer 应返回逐 stage execution report 和最终 decisions/report，summary 明确区分二者；最终审计必须
  以完整 policy decisions 为事实来源。
- `_audit()`、`_ScoreStats`、确定性 reservoir sampling、flags 统计和中英文样本导出是 WMT report
  policy，继续留在 workspace；可拆到 `scripts/wmt19/_filter_audit.py`，不为此增加 AnyDataset 通用
  reporting framework。当前硬编码 `bicleaner_score` 的 score audit 只适用于 model-v2 metrics，应做
  policy-specific audit 或明确限制该选项，不能假装对 model-v1 通用。
- 正式 `input_id` 必须来自 pinned `WMT19.spec` 和 published policy identity，不能允许任意
  `--input-id` 把不同 source 冒充为同一个 cache universe。实验隔离使用独立 run/report id、cache root
  或显式 experiment namespace，不能覆盖 semantic input identity。
- `devices: str | tuple[str, ...]` 和默认字符串 `"auto"` 是正确契约：自动设备选择必须原样交给实际
  executor，只有显式逗号列表才转为 tuple。stage-specific CPU/GPU、batch 和 worker 参数属于 operation
  plan，不进入 policy semantic identity；policy adapter 可生成有序 stage execution options，但脚本不再
  按 `MODEL_V1` 分支。
- CLI 对 batch、process、prefetch、shard、writer、sample interval 和 audit count 等数值应在 argparse
  adapter 使用一致的正数/非负数类型校验；跨字段约束由 config/executor 单点维护，避免参数进入长任务后
  才失败。
- GPU 采集没有 TTS 或 filter 语义，已移到中立的 workspace-private
  `scripts/_telemetry.py`，继续作为可选外部观测，不进入
  AnyDataset mandatory runtime。另一方案是等多个工程确实需要统一 callback contract 后下沉 AnyTrain；
  当前只有单一实际调用方，不先扩张共享 API。
- 回归测试覆盖：`MODEL_V1` 只从 registry 解析一次完整 ordered policy；各 stage decision coverage 和最终
  counts 均基于原始 universe；audit 包含前级 reject；失败路径关闭 source/selection；生产 identity 不可由
  CLI 伪造；`--devices auto` 保持字符串，显式设备列表保持 tuple。

### `translation.py`

- `WMT19Translations` 作为全量双向 Qwen translation store 的 workspace 资源入口应保留；raw
  WMT19 负责生产 universe、filter 只在 fixed read 时投影的语义也是正确的。
- `split` 当前同时作为 Hugging Face split expression、物理目录名和手写 `source_id` 的一部分，
  但 `WMT19Translations` 没有维护对应不变量。默认路径不得直接拼接未经验证的 split；source
  identity 应来自同一个 pinned WMT19 source descriptor/spec identity，不能再单独维护可能碰撞的
  slug 规则。
- `zh-en`/`en-zh` 的 branch id、source/target language、`from_role` 和 `into` role 是一份 WMT19
  direction contract。它已收敛到一个 private direction table；`direction(source=..., target=...)`、
  `bind()` 和 `translation()` 复用同一 binding，`WMT19TranslationDirection` 也验证 canonical mapping。
- 读取现有 store 时不需要 translation backend。当前 `_UnavailableBackendFactory` 只是为了满足
  `machine_translation()` 强制 provider 参数而伪造一个必然报错的 provider；这是 AnyDataset
  reader/producer 契约未拆开的信号，不应成为 workspace 的长期协议。
- workspace-local 方案是继续把 fake provider 隔离在一个 private reader adapter 中；推荐方案是
  AnyDataset 允许 read/status collection 不绑定 provider，并仅在 `produce()` 时要求
  `TranslationProviderFactory`。`provider_id` 仍需保留，用于校验所读 store 的语义 identity。
- translation、speech 和 speaker-grid 的默认 root 都应直接基于 `datasets_home()`；跨盘容量部署
  由规范逻辑路径下的文件系统软链接处理，不进入 Qwen resource resolver。各资源 binding 只持有
  自己的相对路径和显式标准 store `root`。
- model、revision、prompt/decoder protocol 和所有会改变输出的生成参数共同组成 provider
  identity。当前 `DEFAULT_PROVIDER_ID` 与 `scripts/wmt19/translation.py` 中实际 AnyTrain config
  分开维护；后续使用一个 pinned Qwen translation spec 同时构造 backend 和 semantic id，物理
  `cache_dir`、device、`local_files_only` 不进入 identity。
- batch size、worker、cost 和 work metric 是 producer execution options，不是逻辑资源 identity；
  workflow 可以传给 `bind()`，但它们不能混入 dataset/provider id，也不应驱动 read path。
- 当前全量双向 producer 正在写
  `$STATIC_HOME/datasets/wmt19/machine_translation/qwen3-0.6b/train`。完成并 seal 前不得改变
  provider id、dataset id、source id、branch id 或默认 root；结构清理先保持这些值逐字兼容，
  identity/path 迁移另行发布和验证。

### `scripts/wmt19/translation.py`

- 该模块保留为 pinned WMT19 Qwen translation 的生产 workflow，但目标只负责 command/config、选择
  branch、传递 execution options、显式 seal source 和写报告；Qwen backend、prompt/tokenizer 语义、
  provider identity 与 direction contract 不应在脚本内再次定义。
- `QwenBackend` 当前只把 AnyDataset `Lang` 转成 `.value` 后转发给 AnyTrain `QwenTranslator`。
  `Lang` 本身是 `StrEnum`，满足 AnyTrain 的 string protocol，这个 wrapper 没有增加语义，反而丢失
  translator 的 `name`/`config_hash` 等能力，应删除。lazy backend factory 由统一 binding 提供。
- 当前资源模块的 `DEFAULT_PROVIDER_ID` 只覆盖 model、revision 和 max-new-tokens，脚本则另行固定
  bfloat16、deterministic generation、prompt/decoder implementation；AnyTrain 的 prompt 代码变化可能在
  provider id 不变时改变输出。model、revision、dtype、generation options、prompt/decoder protocol version
  必须来自同一个 pinned semantic spec；cache directory、local-files-only、device 等 load options 与 semantic
  identity 分离。
- 已确认采用共享方案：AnyTrain Qwen translation 增加明确的 semantic spec、独立 load options、lazy
  backend factory 和 tokenizer-only planning estimator；workspace 只声明 pinned WMT binding、当前 legacy
  provider id compatibility 以及 row/direction adapter。workspace-local `QwenTranslationBinding` 虽能先阻止
  配置漂移，但会继续复制 AnyTrain prompt/tokenizer 语义，不采用为长期方案。
- AnyTrain 现有 `QwenTranslatorConfig.hash_dict()` 把 `cache_dir`、`local_files_only` 等 load kwargs 计入
  `config_hash()`，不能直接拿来作为 store provider identity。新增 semantic identity 时只编码会改变输出的
  配置并显式版本化 prompt/decoder；不得就地改变当前正在生产的
  `qwen-translation-v1:Qwen/Qwen3-0.6B:c1899de289a04d12100db370d81485cdf75e47ca:max-new-tokens=256`
  或既有 dataset/source/branch id。
- `QwenPromptCost` 中 tokenizer 加载、`translation_prompt()` 和 token counting 属于 AnyTrain estimator；
  workspace adapter 只从当前 direction 的 lightweight cost row 取得 source text 并传入 source/target language。
  AnyDataset 继续只拥有通用 callable cost 和 `TranslationProviderFactory`，不新增 Qwen-specific provider。
- `QwenOutputTokens` 并没有观察模型真实 generation token ids，而是对 decode 后文本再次 tokenize；当前
  `target_tokens` 名称和测试中的 “actual” 表述具有误导性。作为 post-output work proxy 时改名为
  `decoded_target_tokens` 并由同一 AnyTrain estimator 计算；若性能口径确实需要真实 generated tokens，
  应另行设计 backend/runtime metrics contract，不能用 retokenization 冒充。
- `_costs()` 与 `_work_metrics()` 重复手写 zh-en/en-zh 的 role/language 映射。它们应消费 `translation.py`
  已确认的 private direction table/binding，避免 resource、provider、cost 和 metric 对同一 branch 给出不同
  role contract。
- 当前 `--status` 仍强制要求 `--branch`，但 status 分支调用 `resource.status()` 并完全忽略该参数。CLI
  改为明确的 `status`/`produce` typed command：status 不要求 branch、device、cache 或 model options，且不
  构造 backend/cost estimator；produce 才要求 branch 并接受执行参数。默认 `device="auto"` 保持原样交给
  AnyDataset，显式生产设备仍只允许 CUDA。
- 先读取 durable branch status、完成时不加载模型、每次只生产一个 branch，以及两个 branch 均 sealed 后
  显式 `source.seal()`，都是正确的 resumable/concurrent publication 语义，应保留。它们不下沉为隐式自动
  seal 行为。
- `_write_json()` 与 translation-speech workflow 重复同一原子 report writer，且已有第三份 TTS helper。
  合并为中立的 workspace-private `scripts/_io.py`（或等价单一 helper），保持 parent mkdir、同目录临时文件、
  `os.replace()`、deterministic keys 和严格 JSON；不依赖 AnyDataset 私有 store JSON API。
- 测试拆分为 workflow command/report、workspace WMT binding 和 AnyTrain estimator/backend 三层；覆盖 status
  零 backend/tokenizer load、direction table parity、prompt cost 与实际 backend spec 一致、decoded metric
  命名、legacy provider id 稳定、semantic identity 对输出配置敏感且对 cache/device/path 不敏感。

### `scripts/wmt19/translation_filter.py`

- 该模块保留为 growing WMT19 translation branch 的 model-v2 decision workflow。现有核心语义正确：每个
  branch 独立追随完整 committed translation universe，decision selection 只投影 `open_live()` reader，
  不减少后续 speech producer 输入；追上当前 prefix 后轮询，只有 upstream sealed 且 decision coverage 完整
  才退出。
- `_decisions()` 当前直接调用 `filter_rule(MODEL_V2).bind(...)`，仍把 published policy 当成单个
  `FilterRule`。目标改为消费 workspace policy registry 和 shared `FilterPipeline` 的 live
  status/produce/open binding；即使 `MODEL_V2` 当前只有一个 stage，workflow 也不依赖这一实现事实。
- `metrics=True` 和 `max_new_samples=decision_window` 共同参与持久化 decision catalog contract。
  `decision-window` 不只是吞吐参数，随意改变会让同一 branch 的 published catalog contract 冲突；canonical
  binding 固定为 translation `DEFAULT_FRAGMENT_SAMPLES`。实验要改变 window 时必须使用隔离的 decision
  namespace/root，不能通过普通生产 CLI 重解释当前 catalog。
- `_BRANCHES`、target-only selector 再次复制 translation direction contract。branch id、source/target language 和
  canonical SOURCE/TARGET role 全部从 `translation.py` 已确认的 private direction table 取得；两个 branch
  继续使用独立 universe/decision identity，但共享同一个 model-v2 policy identity。
- speech-quality decision identity 还必须包含实际 waveform provider 的 `provider_id` 和 output view；
  同一 translation lineage 下不同 TTS backend 或编码 contract 不得复用 decision cache。
- 当前单个 parser 让 status/read 接受 batch、writer、device、once 等无意义参数。改为 typed subcommands：
  produce 只持有 branch、device、filter execution 和 polling options；status 只持有 branch/resource path；
  read 只持有 branch、sample count、timeout 和 polling options。`device="auto"` 保持有效，错误文案同步列出
  auto/cpu/cuda；status/read 不解析或构造 predicate execution dependencies。
- 先读 upstream/decision durable status、只在存在缺口时调用 `produce()`、`--once` 每次最多处理一个
  committed window、赶上后 sleep，以及 read path 的 `finally close()` 都应保留。translation 和 decision
  status 不构成跨 store 原子快照，报告应承认它们是相邻观测，不因短暂增长差异误判为 corruption。
- `_materialization_status()`、`_decision_status()` 使用公开 `MaterializationStatus`/`DecisionStatus` 类型，
  不继续以 `Any` 隐藏字段契约。选择哪些字段进入 CLI JSON 是 workspace report policy，不要求 AnyDataset
  增加通用 serializer。
- 正数、非负数和 optional-positive argparse validators 已在多个 workflow 重复，统一进入
  workspace-private `scripts/_argparse.py`；不把 CLI 文案和 argparse 类型放进 AnyDataset。
- 暂不新增公开 `WMT19TranslationDirection.filter()`/`quality()`。当前 generated-translation quality 只有维护
  workflow 消费，先由 private policy binding 提供；出现真实非 workflow 消费者后再决定是否提升公开链。
- 回归测试覆盖：produce backlog/caught-up/once/sealed 状态机；status 不构造 predicate；canonical window
  不可由生产 CLI 改写；两个 branch 的 decision universe 不碰撞；read 在第二个 open、wait 或 sample summary
  失败时关闭全部已打开 reader；`auto` 与显式 device 校验一致。

### Historical migration of `scripts/wmt19/translation_speech_audit.py`

- 迁移前入口只审计 `cycle_v1` 的固定前缀；当时尚未形成可供资源链消费的 published speech
  decision contract。这是本节后续设计判断的历史前提，不是当前行为。
- 当前入口按 provider/lineage 重建公开 speech resource，并调用资源自己的
  `quality_decisions().produce(...)`。`follow` 追随 growing waveform，`audit` 验收固定前缀；二者
  发布同一可复用 decision，`.quality()` 消费同一 decision selection。
- 当前 Qwen 默认 lineage 是 `cycle_v3`。`cycle_v1` 只能显式选择，`cycle_v2` 是显式 rollback，
  `random_v2` 是历史 lineage。脚本不通过 root 或 location 推断 lineage。
- 迁移中删除 `_CycleV1Speech` 私有子类的结论仍然成立：audit 直接消费公开资源，不访问
  `_branch()`、`_roles()`、`_speaker_ids()` 等私有实现。
- `_TranslationBranchFactory`/`_translation_decisions()` 改用上一节确认的 private translated-quality policy
  binding，不再直接取 `filter_rule(MODEL_V2)`。speech projection 继续按 stable sample id 把 translation
  selection rebase 到一一派生 waveform universe，并在任一 open/project 失败时关闭 decisions 和 speech。
- 当前 audit universe 是“model-v2 accept selection 中的前 `samples` 条”，所以 speech cache identity 合理地
  依赖 translation policy、branch 和 prefix length，但它不覆盖被上游拒绝/review 的 speech row。若审计通过
  并决定发布正式 speech policy，必须用新 identity 在完整 speech universe 上生产 speech decisions，再由
  shared `FilterPipeline` 与 translation decisions 做 ordered intersection；不能提升或复用当前 prefix cache。
- `_PrefixDataset` 只补了 length/index/sample-id/cost-row，遗漏 universe identity、global index、shuffle、
  sealed 和完整 ownership contract。待已确认的 AnyDataset Selection 清理完成后，使用 shared prefix/index
  selection 保留原 universe 和资源生命周期；不继续维护 workspace dataset wrapper。
- `SpeechQuality` predicate/profile 位于 AnyDataset、Whisper/UTMOS/SpeechEvaluator 位于 AnyTrain，这个分层
  正确。workspace 继续拥有此次审计的 thresholds、模型选择、branch/prefix、报告口径和 candidate rule
  identity，不复制 ASR、MOS、text comparison 或 batch evaluation 实现。
- 当前 content id 只记录 `large-v3`、`tarepan/SpeechMOS:v1.2.0:utmos22_strong` 和 profile values，未固定
  Whisper artifact/decoder、UTMOS 精确 commit/weights、text normalization 和 evaluator implementation；
  相同 filter identity 可能随共享实现或远程 tag 漂移。`ANYDATASET_FILTER_DEVICE` 在 worker 内必须存在，
  factory 不再静默回退 CPU。
- 已确认采用共享方案：AnyTrain 为 Whisper、UTMOS 和组合 `SpeechEvaluator` 提供冻结 semantic config/
  identity，并分离 device、cache、download/local-only 等 load options。该能力已有 workspace、qwen3-omni 和
  audio-representation-generator 多个真实消费者。workspace 将 evaluator identity 与 AnyDataset profile
  payload 组合成 rule content id；现有 audit cache identity 先保持兼容，未来正式 policy 使用新的完整
  identity，不能静默重解释旧 metrics。
- `status` 当前只打开 selected input 并报告 available/requested，不检查 audit decision coverage。要么改名为
  `ready`，要么明确输出 translation decisions、speech materialization、selected prefix 和 audit cache 四层
  状态。status/ready 与 audit 使用独立 typed config，前者不接受 device、batch、reader/writer 参数，也不
  构造 evaluator。
- 两个 branch 应各自原子写入 report，再在全部成功后写 aggregate summary；当前第二个 branch 失败会让第
  一个已经完成的最终摘要只存在于 cache/stdout。复用已确认的 `scripts/_io.py`，保留 partial run 可恢复性。
- `_summary()`、role metrics 和 quantiles 是此次 WMT audit report policy，留在模块内。quantile 必须明确
  nearest-rank 或线性插值定义，不能依赖 `round()` 的 banker's rounding；报告同时记录 evaluator semantic
  identity、profile、sample-id/prefix identity 和依赖 revision，且拒绝非有限数字。
- 回归测试覆盖：公开 `cycle_v1` resource 与既有 v1 dataset/input identity parity；status 零 evaluator
  load；translation-selection 到 speech 的 sample-id rebase；prefix 不足和 projection 失败资源关闭；input
  identity 对 branch/samples/policy 敏感而对 root/device/cache 不敏感；每 branch 原子报告与 partial failure；
  evaluator identity drift；正式 policy 不复用 audit-prefix generation。

### `scripts/wmt19/translation_speech.py`

- Python 入口默认运行 CosyVoice3，同时支持 Qwen、MOSS 和 Spark，不是 Qwen 专属 workflow。它已位于
  中立路径；现有 Qwen job wrapper 继续保留，只调用中立入口并显式固定
  `--provider qwen`。脚本入口不保留旧模块的转发兼容层，同批更新 wrapper、文档和测试。
- CLI 改为 typed `status` / `produce` 子命令。`status` 只接收定位逻辑 store 和冻结 identity 所需的参数，
  不解析 device、batch、worker、cache 等生产参数；`produce` 保留已经确认的 `device="auto"` 默认行为。
- 使用 workspace-private typed provider binding 统一资源构造、provider-specific 配置和 report projection；
  脚本不再复制 `WMT19TranslationSpeech` 已负责的 provider 组合校验。该 binding 只装配 WMT19 资源，不建立
  覆盖所有 TTS 资源的大型公共基类。
- 真正通用的 paired TTS 仍按已确认的边界进入 AnyDataset：统一 source bootstrap、generated-source
  reference 和 target synthesis 协议；CosyVoice、Spark、MOSS 通过不同 backend config 组合该协议。Qwen
  不属于 paired-reference 模式，但共享同一 materialization workflow。CLI 同时补齐资源层已有的 Spark
  bootstrap 配置，避免公开资源可构造而生产入口不可运行。
- Qwen prompt cost 不再从私有 `_qwen_translation_speech` 导入；改用已确认由 AnyTrain 提供且带 semantic
  identity 的 estimator/binding。workspace 只选择 estimator 与 batching policy，不手写聊天模板或重新计算
  provider token cost。
- 保留当前正确的追随状态机：speech coverage 不能超过 translation、只生产已完成的上游范围、没有缺口时
  不启动生产、上游 sealed 后触发 speech 最终 seal。两处分支完全重复的 `speech.produce(...)` 参数合并为
  单一执行路径，branch 到 language 使用 translation 的统一 direction table。
- 长期 follower 不再把每轮 event 永久追加到内存；事件继续逐条输出，最终报告只保留累计摘要与有界的最近
  事件。report 只投影当前 provider 有效的字段：非 Qwen 不记录默认 speakers，Qwen 记录资源构造时冻结的
  `resolved_qwen_lineage`，不能写可能为 `None` 的原始 CLI 参数。
- 原子 JSON 写入、status serializer 和 argparse 数值 validator 复用已确认的 workspace-private shared
  helpers。回归测试覆盖四类 provider 的构造与 report、status 零 backend/estimator load、resolved lineage、
  coverage 越界、无缺口不生产、最终 seal、长期 follower 的有界内存，以及 `device="auto"` 默认值。

### `scripts/wmt19/translation_speech_tokenizer.py`

- 该入口处理 `WMT19TranslationSpeech.tokenize(...)`，资源契约并不限定 Qwen。它已位于中立路径并提供
  provider-neutral job；现有 Qwen wrapper 继续保留，
  只负责显式固定 `--provider qwen` 和既有 Qwen 运行 preset。
- 不与 translation-speech producer 合成一个 CLI：waveform 与 tokenizer 是两个独立物化阶段，但共享上一节
  确认的 typed `TranslationSpeechConfig`/provider binding。入口补齐 CosyVoice2/3、Qwen、MOSS 和 Spark，
  不再在脚本中重复 Qwen speakers/lineage 的构造规则。
- tokenizer 名称来自 workspace 的 pinned audio-tokenizer registry，支持 BiCodec、GLM4 和 LongCat；删除只列
  前两者的 `_tokenizer_names()`。registry 继续只描述 semantic provider contract，不能写入依赖数据分布和
  设备的运行 batch preset。
- CLI 改为 typed `status` / `produce` 子命令。status 不持有 device、batch、worker 或 polling 参数，也不构造
  TTS backend 或 tokenizer backend；produce 同时支持 `--device` / `--devices`，内部统一为
  `str | tuple[str, ...]`，默认保持 `auto`。
- 当前 GLM4 `16`、BiCodec `24` 是 Qwen speech 的 launch preset，不是通用 tokenizer 默认。中立入口使用
  `TokenizedView` 的通用执行默认；保留的 Qwen wrapper 显式传入既有 preset，从而不改变现有生产行为，也不
  把硬件调优参数写进 tokenizer identity。
- 与 speech producer 完全重复的 coverage、poll、final-seal 和 bounded-event 状态机提升为
  workspace-private `scripts/_materialization.py`（或等价 helper）。它表达“派生 materialization 追随 growing
  upstream”的 workflow 策略，不进入 AnyDataset；AnyDataset 继续只负责 `TokenizedView`、provider binding
  和 materializer。Common Voice 与 WMT19 CLI 也不合并。
- 报告记录 resolved speech provider/lineage、tokenizer provider identity 和 output view，不再只写可能为
  `None` 的原始 `qwen_lineage`。长期模式不无限保存 events；report writer、status serializer 和数值 validator
  复用已确认的 shared helpers。
- 回归测试覆盖全部 speech provider、三个 tokenizer、single/multi/auto device、status 零模型加载、shared
  follower 的 coverage/final-seal/有界事件，以及 Qwen wrapper 继续使用 GLM4 `16`、BiCodec `24`。

### `scripts/wmt19/qwen_tts/speech.py`

- 该模块同时承担 text/speaker projection、Qwen provider factory、waveform-to-Opus 编码和两种
  materializer 组装，职责边界不稳定。`materialize_qwen_tts_speech()` 没有生产调用方，正式
  `wmt19_speaker_grid.py` 又维护了另一套生产组装；不要继续在本文件上堆参数或抽象基类，迁移后删除。
- `SelectedTextDataset` 只实现 `len/getitem`，会丢失上游 `sample_id`、`global_index`、cost、sealed 和
  close/context-manager；`SpeakerIdDataset`/`SpeakerCartesianDataset` 也没有完整转发这些契约。已确认
  采用共享方案：AnyDataset 补齐 speaker adapter 的 identity、批量访问和生命周期，并提供通用 item
  projection。workspace factory 只声明 WMT19 的 text refs 和 speaker assignment，不再复制 wrapper。
- `QwenProviderFactory` 的 model/revision/generation/encoding identity 不完整，默认值还允许 workflow
  间漂移。Qwen translation speech、speaker-grid 和 smoke 共用一个 workspace-private pinned binding；
  它固定 snapshot revision、dtype/attention、language/instruct、runtime options、speaker validation
  和 semantic provider id，但不把 cache、device 或绝对路径写进 identity。
- `QwenOpusProvider` 与 `_qwen_translation_speech.py` 的 encoder 已分叉为 torchaudio/裸 bytes 和
  PyAV/`FileBytes` 两种行为。waveform-to-file/Opus wrapper 下沉 AnyDataset，统一 codec、sample-rate、
  bitrate/compression 和 file payload contract；workspace 只选择 pinned 参数。
- 历史 `qwen-tts-speaker-grid-opus` provider id、input id、路径和 manifest 继续作为旧 store 的只读
  contract。新的完整 provider identity 必须显式版本化并发布到新 store，不能在原目录上静默重解释旧
  waveform。迁移测试必须覆盖旧 store 可读、Qwen revision/Opus 参数 drift、provider lazy load、pickle
  和 worker 生命周期。

### `scripts/wmt19/qwen_tts/tokenizer.py`

- 该模块处理 WMT19/Qwen speaker-grid manifest、variant 和完整二维 grid，继续留在
  `scripts/wmt19/qwen_tts/`；它与 provider-neutral translation-speech tokenizer 不是同一个 workflow。
- 删除脚本内直接拼装 `ViewMaterializer` 的做法，改为 workspace-private speaker-grid tokenization binding。
  binding 复用统一 audio-tokenizer binding，但继续持有 grid schema、manifest、logical resource 和路径契约；
  WMT19 sidecar 不进入通用 AnyDataset tokenization API。
- 不能机械替换成当前 `TokenizedView`：旧 grid store 没有显式 `dataset_id`、schema/output id，直接切换会改变
  已发布 provenance。实现前先逐字段做 parity，现有 dataset/input/provider/output identity 和路径逐字保持；
  shared `MaterializedViewBinding` 可表达 legacy contract 后再收敛构造逻辑。
- 当前 `input_id=f"qwen-tts-grid-{input_root.name}-{split}"` 不能区分同 basename 的不同 grid，但本轮也不能
  原地换 hash。由 workflow 严格绑定 source/target manifest 弥补：produce/resume 前比较 manifest；已有 store
  缺 manifest 时直接拒绝，不能把当前 source manifest 事后附会到未知数据；新发布使用原子 sidecar 写入。
- 删除仅检查 `.ready + dataset.json` 的 `_ready()`。始终通过 materializer status/provenance 判断状态，不能因
  ready shortcut 跳过 input/provider/output drift。CLI 改成 typed `status` / `produce`；status 解析 manifest
  和 store provenance 但不加载 tokenizer，produce 可恢复且 sealed 后执行完整 grid 验收。
- input/output root 必须不同且不能互相嵌套，在任何目录写入前校验。三个同义执行层
  `materialize_qwen_tts_tokenizer_grid()`、`prepare_tokenizer()`、`_materialize_tokenizer()` 合并为一个 typed
  workflow；报告记录 source manifest identity、tokenizer provider identity、store status 和最终 grid shape。
- 保留 job 的现有运行 preset：BiCodec/GLM4 batch `8`，LongCat batch `1`。这些参数只属于 launch config，
  不进入 tokenizer semantic identity。
- `SpeakerAudioGrid` 持有底层 dataset 却没有 `close()`/context manager。已确认采用共享方案：AnyDataset 为
  `SpeakerAudioGrid` 及其 selection 补正式生命周期转发，覆盖 loader、selection、observer 和 tokenizer
  workflow；workspace 不增加临时 closer wrapper。成功和失败验收路径都必须释放底层 store。

### `scripts/wmt19/qwen_tts/bpe.py`

- 该模块定义“从 WMT19/Qwen speaker-grid 的 BiCodec semantic stream 训练 BPE”的 source/corpus policy，
  继续留在 `scripts/wmt19/qwen_tts/`；BPE artifact 的命名、定位、manifest 和加载统一使用已经确认的
  `zhuyin.tokenizers.audio_bpe.Artifact`，脚本不再复制 artifact 领域规则。
- `BPEConfig` 分为 source、`Artifact` 和 execution 三层。训练前要求 BiCodec grid sealed、provider identity
  等于 pinned BiCodec binding、manifest 完整且与物理 cell 顺序一致；source identity 使用 speaker-grid
  logical identity、manifest digest、BiCodec provider identity、split 和 ordered corpus prefix，不使用含绝对
  路径的 `dataset.spec.to_dict()` 作为 lineage。
- 当前 `--sample-limit` 实际限制 flat grid cell，不是 WMT19 source sample。改名为 `--cell-limit`，manifest
  明确记录 ordered cell prefix；现有 `_samples_N` 物理 artifact 目录名保持不变。空 semantic sequence 明确
  失败，不能静默跳过后让实际 corpus 数量小于声明 prefix。
- 删除硬编码 `SEMANTIC_CODEBOOK_SIZES=(8192,)`，从 pinned BiCodec structured spec 的 `semantic` stream
  推导 codebook size。`semantic_frames_for()` 作为 Qwen-grid corpus adapter 留在 workflow，但使用
  `SemanticGlobalView` 和 stream spec 校验，不重新发明扁平 audio-code contract。
- CLI 改为 typed `status` / `train` / `evaluate`。已有 artifact 必须验证 workspace manifest 后才能复用，
  不能仅凭 `codec_bpe.json` 存在加载；普通复用不重新覆盖 canonical `eval.json`，其他语料评估通过
  `evaluate --report ...` 写独立报告。
- 删除 `--overwrite` 和训练前 `shutil.rmtree()`。BPE state、workspace manifest 和 canonical eval 全部写入
  sibling staging，验证可重新加载后再原子发布；失败不破坏已有 artifact，identity 已存在但 contract 不同
  时要求选择新的 revision/path。
- AnyTrain `CodecBPE.train()` 的隐式 `max_frames=1_000_000_000` 会改变实际训练 corpus，必须作为冻结 trainer
  参数写入 manifest。已确认采用共享方案：AnyTrain 提供 frozen `CodecBPETrainerSpec`/semantic identity，
  覆盖 trainer 实现和会影响输出的底层 `tokenizers` contract；LongCat/BiCodec 共用。workspace manifest
  组合 trainer identity、source identity 和 artifact 参数，并绑定序列化 state 的 format、path、bytes 与
  SHA-256。
- 历史 standalone BPE job 已移到 `jobs/wmt19/qwen_tts/speaker_grid/bpe.sh`，不保留旧
  wrapper。grid/cells 在 train、evaluate 和失败路径均通过已确认的 AnyDataset lifecycle 协议关闭。
- 回归测试覆盖 source/provider/manifest/order drift、cell prefix、structured semantic validation、空序列、
  trainer identity/max frames、已有 artifact 严格复用、staging 失败不覆盖，以及当前完整/`_samples_N` 路径
  parity。

### `scripts/wmt19/qwen_tts/wmt19_speaker_grid.py`

- 这是 Qwen speaker-grid 的唯一正式生产入口；`speech.py` 不再保留第二套 materializer。WMT19 source
  filter、role-to-language、offset/limit、flat row 顺序和 sidecar manifest 是该 workflow 的业务语义，
  可以继续留在这里；speaker projection、provider construction、Opus encoding 和 ready/status 则委托
  shared binding。
- standalone smoke 移出 WMT19 目录后，本模块改名为更直接的
  `scripts/wmt19/qwen_tts/speaker_grid.py`；不保留 `wmt19_speaker_grid.py` 转发层。生产 job、测试和文档在
  同一提交切换，避免继续用文件名前缀弥补目录已经表达的 WMT19 语义。
- 当前 `SpeakerGridDataset` 通过 `getattr(dataset, "global_index")` 猜测 provenance，manifest 又重新
  打开一次 source dataset 计算 indices。目标是由 source binding 提供稳定 sample identity/universe，
  物化和 manifest 共享同一份冻结 source snapshot；`source_index` 继续保留在历史 manifest，但新 manifest
  同时记录 sample id，不能把位置编码当作跨 store identity。
- `speaker_grid_variant()` 只包含 split/offset/limit，未覆盖 filter、roles、speakers、model revision 或
  编码参数；不同配置可能写入同一物理目录。历史路径必须保持可读，新发布的 variant/manifest 必须包含
  完整 source/provider/output contract，并在 identity 变化时选择新目录，不能覆盖既有 store。
- `.ready` 命中时当前直接重写 manifest，`ENOTEMPTY` 也可能把并发或错误状态当成成功。改用 shared
  materialized-view status/provenance：先验证 input/provider/output/manifest 一致，再只读返回 ready；
  生产 manifest 与 summary 一起原子发布，失败不能留下可读但 provenance 不明的半成品。
- manifest 应记录 source logical identity、filter policy/content id、ordered roles/speakers、Qwen
  provider semantic id、audio encoding contract、flat count 和 source-id/row mapping。绝对 output path
  只用于报告，不进入 identity。成功、异常和 resume 路径都必须关闭 source dataset/provider。
- 回归测试覆盖 sparse selection 的 sample-id parity、source snapshot 只构造一次、role/lang 与 row 顺序、
  不同配置不碰撞路径、旧 store 兼容、provider/output drift、manifest 原子发布和失败后的资源关闭。

### `scripts/wmt19/qwen_tts/speaker_grid.py`

- 该模块是 standalone smoke/debug workflow，不应再依赖将被删除的 `speech.py` materializer。它可以复用
  同一个 pinned Qwen binding 和通用 materializer，但本地文本 dataset、debug root 和 WAV 导出仍属于
  smoke 自己的语义，不要与 WMT19 production manifest 共用 identity。
- 它不消费 WMT19 source，应移动为 `scripts/qwen_tts/speaker_grid_smoke.py`；对应 job 移到
  `jobs/qwen_tts/speaker_grid/smoke.sh`。腾出的 `scripts/wmt19/qwen_tts/speaker_grid.py` 名称由上一节的
  正式 WMT19 producer 使用，二者不保留同义 alias。
- 当前 `--overwrite` 直接递归删除 output/export，且未校验两个 root 的嵌套关系；改为 sibling staging 或
  明确的临时 debug root，拒绝危险的 nested path，避免 smoke 命令误删用户目录。导出文件和 JSON 只作为
  debug artifact，不进入正式 asset catalog。
- `export_grouped_wavs()` 打开 `SpeakerAudioGrid` 后没有 finally/close。AnyDataset 生命周期补齐后必须用
  context manager，覆盖导出成功、写 WAV 失败和 manifest 写入失败；测试验证底层 store 在异常路径也关闭。
- smoke 的 manifest 仅描述内存文本和 speaker 顺序，不能被正式 WMT19 loader 当作 source lineage；名称和
  文档明确标成 debug-only。

### `scripts/wmt19/qwen_tts/migrate_speaker_grid_lang.py`

- 这是一次性 store metadata migration，不是 Qwen provider workflow。它当前直接重写 `samples.parquet`，
  仅靠可选 backup 恢复，失败可能留下半写 manifest；迁移后并入 workspace/AnyDataset 的事务化 metadata
  patch primitive，使用 staging + 校验 + 原子替换。
- role-to-language 仍来自 WMT19 speaker-grid manifest，但校验必须同时确认 manifest flat order、sample
  count、sample id 和 store provenance；不能只用 `sample_index` 位置推断。迁移报告保留旧路径和样本数，
  不改变 audio payload、provider id 或历史 store identity。
- 完成已发布 store 的迁移并验证后，删除独立的 destructive `--overwrite`/backup 分支；未知 manifest、
  非完整 store 或 identity 不匹配时直接失败。

### `scripts/wmt19/qwen_tts/speaker_grid_selection.py`

- “任一必需 speaker cell 超过 duration 就拒绝整个 source”是 WMT19 业务规则，继续留在 workflow；扫描
  只读取 `cost_row()` metadata、不加载 waveform/tokenizer payload，这个性能边界要保留。
- 当前实现依赖 `SpeakerAudioGrid`、`SampleManifestEntry` 和物理 manifest layout，并在 `main()` 中没有
  关闭 grid。AnyDataset 提供 typed grouped-metadata selection 后，workspace 只传 source grouping、role
  和 duration policy；生产/验证路径统一 context manager。
- selection identity 不应继续 hash `dataset.json`、Parquet 或绝对 root。它绑定 source logical universe、
  WMT lineage、grid manifest/provider identity、policy version 和 ordered source membership；历史
  `source_index` 文件保持可读，新 selection 使用 sample id rebase。
- 当前 publish 的 staging/rename/已有内容校验方向正确，继续保留；manifest、audit、source list 必须
  canonical JSON 且 `allow_nan=False`，任一 drift 明确拒绝，不能覆盖旧 revision 或把新 policy 附会到旧目录。
- 回归覆盖 max duration、空/缺失/非有限 metadata、完整矩形保持、同一 membership 在 waveform/tokenizer
  sibling 间 rebase、atomic publish、已有 artifact parity 和异常路径资源关闭。

### `translation_seed.py`

- 当前没有生产入口、resource loader 或其他源码消费 `TranslationSeedDataset`；仓库内只有该模块
  自身测试和说明文档引用。现有双向 translation 已由 AnyDataset 的两个 branch/request 直接
  生成，不经过这个 flat seed wrapper。
- 该 wrapper 把每个 corpus pair 展开为两个 row，并在反向 row 中把原 `Role.TARGET` 重写为
  request `Role.SOURCE`。当前 translation store 则始终保留 WMT corpus 的 SOURCE/TARGET role，
  通过 branch 的 `from_role`/`into` 表达生成方向；两种 role 语义不应继续并存。
- `global_index = 2 * source_global_index + direction` 只是位置编码，不是稳定 logical identity。
  wrapper 没有 `sample_id()`/universe identity，也没有透传 cost、shuffle、sealed 和 close 等 dataset
  contract；不应为了保留一个无消费者 API 而继续补成另一套 AnyDataset adapter。
- `reference_translation()` 是 audit 附件，不属于训练 sample。需要比较 WMT reference 和模型输出
  时，由 workspace workflow 按 branch output 保留的 source `sample_id` 连接 pinned raw WMT，
  并把结果写入独立 audit artifact；reference 不进入 canonical translation store。
- 推荐在确认外部调用方为空后删除 `translation_seed.py`、专属测试和公开文档示例，而不是把它
  下沉 AnyDataset。只有当两个以上真实数据源都需要“parallel pair 展开为规范化 request rows”时，
  才重新设计保留 sample identity 和显式 direction 的 AnyDataset primitive。

### `translation_speech.py`

- 当前主要问题是 provider 分支重复出现在验证、factory、materializer、identity、路径、schema
  和 batching 中。
- 使用一个 workspace-private backend binding 归一化这些差异；不要建立覆盖所有资源的公共基类。
- waveform 解码不能把 Qwen 的 24 kHz 假设施加给其他 provider。
- 测试应优先断言公开行为，逐步减少对 `_provider()`、`_resource_dir()` 等私有方法的直接断言。

### `synthesis.py`

- 与 translation speech 共享 provider binding/configuration，不共享资源基类。
- 合并重复的 `SampleMaterializer` 组装。
- `MossSynthesis` 历史 alias 已在调用方迁移完成后删除；后续只保留
  `SpeechSynthesis`。

### `_cosyvoice.py`

- 保留固定资产、revision、prompt identity、路径和延迟 factory。
- paired schema/helper 可进入 workspace-private `_speech_contract.py`。
- 自定义远程 model 必须有稳定 revision；空白 model、revision 和 prompt id 应明确拒绝。

### `_moss.py`

- source-reference orchestration 属于 AnyDataset，不应继续以临时 sample/schema/collate 形式留在
  workspace。
- MOSS provider 应提供显式 batch synthesis API，避免通过可变 `reference_role` 改变调用行为。
- workspace 只保留固定 model/codec revision、cache/path、identity 和 factory。

### `_spark.py`

- Spark provider adapter 属于 AnyDataset。
- provider identity 使用稳定 `reference_id`，不能写入 `reference_audio` 绝对路径。
- model revision 必须固定；batch API 不能通过临时修改 `prompt_text` 工作。

### `_qwen_translation_speech.py`

- `QwenTTSProvider` 已由 AnyDataset 提供；workspace factory 只固定 snapshot、dtype、attention、
  speaker validation 和 identity。
- 两份 `QwenOpusProvider`/Opus encoder 已经产生 PyAV 与 torchaudio、`FileBytes` 与裸 `bytes`
  的行为分叉。
- waveform-to-file 包装应成为 AnyDataset 的通用可组合 provider；workspace 只选择固定 Opus
  参数并把它们写入 identity。
- WMT19 row 的 source/target `max()` cost 留在 workspace；Qwen 真实 prompt/token cost 由
  AnyTrain 暴露，不能在 workspace 手写聊天模板。

### `qwen_tts.py`

- 公开模块最多到 `zhuyin.datasets.wmt19`。将实现模块改为私有 `_qwen_speaker_grid.py`，由 WMT19 facade
  显式导出 `QwenSpeakerGrid`、`SpeakerGridTokenizer` 和 `qwen_speaker_grid()`；不保留旧
  `wmt19.qwen_tts` 转发模块。公开链保持
  `qwen_speaker_grid(...).filter(...).load()`，默认仍选择 waveform sibling。
- 当前 `SpeakerGridView` 改名 `QwenSpeakerGrid`，明确它是 frozen logical resource；宽泛的 `Tokenizer`
  改名 `SpeakerGridTokenizer`。该 enum 只表示已经发布的 Qwen speaker-grid tokenizer sibling stores，
  不是全局 provider capability registry，也不会因 AnyTrain 新增 backend 自动扩展。
- 音频文件解码复用 AnyDataset 的 `load_audio_file()`，不再维护 payload/path/FileBytes 转换。
- `source_lang` 和 `target_lang` 应按 manifest role 分别验证，不能只验证二者的集合。
- tokenizer resource 必须绑定对应 `AudioView`，传错物理 store 时尽早失败。
- 公开导出只保留上述三个逻辑名称；manifest path/copy/load、physical root/variant、resource binding、
  summary manifest 和 selection publication 不属于公共数据集 API。workspace scripts 直接消费私有
  `_qwen_tts_resource.py` 契约；外部 asset path 和现有物理 store 路径保持不变。

### `_qwen_tts_resource.py`

- 所有 `relative_path` 使用同一个明确基准；不能让同名字段分别相对 datasets home 和
  `wmt19/qwen_tts`。
- `WMT19_QWEN_SPEECH_LINEAGE` 在逻辑 view 构造时解析一次。同一个 frozen view 的 lineage、
  dataset id 和 input identity 不能随进程环境变化。
- speaker-grid registry 同时绑定 logical name、relative path 和 `AudioView`，作为唯一映射来源。
- `speaker_grid_manifest.jsonl` 包含 WMT19 `source_index + Role` 语义，不原样下沉 AnyDataset。
  loader 应先返回 workspace-owned manifest contract，再在 AnyDataset 边界适配。
- manifest copy/publish 是写入型 workflow，移到 `scripts/wmt19/qwen_tts/` 并使用原子发布。

### `_qwen_tts_selection.py`

- 按 source 聚合 duration 并在任一必需 cell 超阈值时丢弃整个 source 是 WMT19 的业务规则；
  它保证筛选后仍是完整的 text x speaker 矩形，应保留在 workspace workflow。
- 当前通过 `cost_row()` 只读取 duration metadata、不加载 waveform/tokenizer payload 的扫描是
  必要能力。AnyDataset 尚无等价的 grouped metadata-only filter，不能机械替换成逐 cell
  `FilterRule`。
- selection schema v2 已删除猜测 AnyDataset 物理布局的 `snapshot()`，改为绑定 canonical waveform
  `universe_id()`、有序 cell `sample_id`、duration metadata 摘要和 speaker-grid manifest identity。
- artifact 只从 canonical waveform 发布；tokenizer 必须以 provenance 明确指向该 waveform universe，
  并在 lineage、duration 与 grid axes 全部一致后通过原子 copy attach 复用同一 membership。旧 schema v1
  revision 不原地覆盖，需用新 revision 重发。
- `source_index` 只在已验证的单一 manifest 内完成 source 到 flat cell 的投影；跨 view rebase 使用完整
  source rectangle 的 cell `sample_id` lineage。
- `apply()` 不应继续加深对旧 `IndexSelection(dataset, indices)` 和公开 `SpeakerAudioGrid`
  中间对象的依赖。AnyDataset 目标边界是 `IndexSelection` 表达真正的 `Selection`、
  `SelectionView` 表达被选 dataset，并逐步吸收公开 grid wrapper。
- AnyDataset 负责 logical universe identity、通用 `Selection`/`SelectionView`、按 `sample_id`
  rebase，以及未来的 grouped metadata selection primitive；workspace 负责 WMT source 分组、
  duration 聚合、grid manifest 语义和 source-to-flat-cell 投影。
- revision、policy、audit、artifact checksum、已发布内容一致性验证和原子 rename 仍属于 workspace
  workflow。现有严格校验和原子发布应保留；canonical JSON 必须使用 `sort_keys=True` 和
  `allow_nan=False`，否则同一 mapping 会因插入顺序得到不同摘要，并接受非标准 `NaN`。
- AnyDataset 的 Selection/SpeechGrid 清理尚在进行，不先新增一个泛化 artifact 发布协议；先收敛
  logical identity 和 selection contract，再决定剩余发布机制是否真的通用。

### `scripts/wmt19_tts/moss_longcat_probe.py`

- 该入口覆盖正式 `status()` 没有覆盖的性能问题：从空 store/resume 状态连续生产 MOSS waveform，
  sealed 后再生产 LongCat sibling，并测量冷打开、顺序、随机和重复 batch 访问。它是显式 benchmark，
  不是第二套 loader 或 production materializer；迁移前入口不保留转发层。
- 删除 `context()`。路径解析使用纯 `dynamic_home()`，真实 job 只 source `jobs/env.sh`；确实要求环境变量的
  provider 由 binding 在生产边界处理。probe 的 root 必须是调用方给定或自动生成的独立 debug root，不能
  默认指向 canonical WMT19 store。
- 当前所谓 fixed-prefix access 实际构造 `tuple(range(count)) * repeats` 并遍历整个 dataset；大 split 会让
  benchmark 本身占用无界内存和时间。增加明确的 `access_samples` 上限，只测有序固定前缀；随机顺序和
  duplicate batch 从同一前缀派生，不物化按 repeat 倍增的 index tuple。
- source、tokenizer 和 execution config 分层记录；所有正数、可选 prefetch、reference seconds 和 repeat
  参数在 CLI 边界校验。`device: str | tuple[str, ...]` 默认 `auto`，交给统一 executor 实现一张可见 GPU
  一个 process；probe 不接受 `device-map`，也不读写 `CUDA_VISIBLE_DEVICES`。
- 直接使用 `produce()` 返回的 `MaterializationStatus`，只在下一阶段边界重新读 status；任何 produce call
  未增加 completed coverage 时立即失败。报告包含 source/provider/output identity、最终 status、实际设备
  topology 和有界 storage/access metrics，并通过 `scripts/_io.py` 原子发布。
- 回归测试覆盖 fresh/resume、无进展、waveform-before-token 顺序、single/multi/auto device、bounded access、
  report 原子写入，以及每次 ready access 在成功和失败路径都关闭 dataset。

### `scripts/_io.py`

- 迁移前的 WMT19-TTS IO 模块已删除。它把旧 speaker-grid stage dict、危险的 `.ready` shortcut、store manifest 读取、JSON/JSONL
  写入和 metrics preview 混成一个宽泛工具箱；当前真实调用方只有待替换的正式 grid、待删除的
  `longcat_view.py` 和 dynamic probe 的 `write_json()`。
- `Stage`/`stage()`/`ready_stage()`/`store_sample_count()` 删除。workflow 使用 AnyDataset
  `MaterializationStatus.to_dict()` 和自己的业务字段；`is_ready_store()` 删除，所有 ready/status 都通过
  materializer provenance 检查，不能只看 `.ready` 与 manifest 可读。
- 新建窄的 workspace-private `scripts/_io.py`，只放已经有多个真实 workflow 使用的 canonical/atomic
  report I/O：JSON 使用 `sort_keys=True`、`allow_nan=False`、UTF-8 与尾换行，先写 sibling temporary file、
  `fsync`/close 后 `os.replace()`。JSONL 只有出现新的实际调用方时再增加，不为现有零调用 helper 保留 API。
- `preview_metrics()` 删除；读取/预览某个业务 report 的 schema 留在拥有该 report 的 workflow。旧
  `tests/test_wmt19_tts_io.py` 改成 `_io` 的原子失败/canonical JSON 测试和 materializer status contract
  测试，不继续测试被删除的 ready shortcut。

### `scripts/_telemetry.py`

- GPU telemetry 是可选的外部运行观测，不含 WMT19/TTS 语义。按 `scripts/wmt19/filter.py` 已确认的边界
  移到 `scripts/_telemetry.py`；当前只有 workspace filter 一个消费者，不先为此增加 AnyTrain callback API。
  report 不可用时可以记录明确 reason，但不能改变主 workflow 的成功/失败结果。
- telemetry 只观察 executor 已获得的可见设备，绝不选择设备或修改 mask。当前只解析数字形式的
  `CUDA_VISIBLE_DEVICES`；UUID/MIG id 会退化为采集整机所有 GPU，可能把其他任务写入报告。查询同时包含
  GPU UUID，并按数字 index、GPU UUID 和 MIG UUID 严格匹配；空 mask、`-1` 和无法解释的 mask 都不能
  静默当成“全部可见”。
- `stop()` 不能在 polling thread 仍可能写 CSV 时关闭文件。停止流程先通知、等待/终止当前 poll，再在锁内
  flush/close；超时作为 telemetry error 报告。长任务不在内存保存全部 `_Sample`，CSV 保留完整时序，内存只
  维护按 device/metric 的 streaming count/min/max/mean 和有界 errors。
- `GpuTelemetry` 改为运行中状态不可重入的 context-managed observer；`start()`/`stop()` 幂等或对非法状态
  明确失败。CSV schema 和 `summarize_gpu_csv()` 的现有字段保持兼容，增加 UUID 只能以可选字段/versioned
  schema 方式发布。
- 回归测试覆盖 disabled/no-binary、数字 index、GPU UUID、MIG/空 mask、poll timeout、stop/write race、
  bounded memory、CSV window summary，以及 telemetry failure 不覆盖主异常。

### `jobs/`

- 所有 workspace wrapper 统一为：从任意目录定位并 source 一次 `jobs/env.sh`，`cd "$WORKSPACE_ROOT"`，
  `exec "$WORKSPACE_PYTHON" -m <one-real-entry> ... "$@"`。普通 wrapper 不再选择
  provider-specific runtime alias 绕过统一 runtime；需要专用环境时，
  调用方在首次 source 前设置 `WORKSPACE_CONDA_ENV` 或 `WORKSPACE_PYTHON`。
- wrapper 不传冗余的 `--devices auto`，也不设置/改写 `CUDA_VISIBLE_DEVICES`。Python 入口拥有统一的
  `auto` 默认；调用方仍可在末尾参数显式传 `--device`/`--devices` 覆写某一个 job。batch、prefetch、writer
  等经过 benchmark 的 workflow preset 可以留在具体 job，但不进入 semantic identity，也不冒充 location
  profile。
- shell 不重复 Python 已有的 branch/tokenizer/domain 校验和错误文案；只保留包装位置参数所必需的 usage
  检查。全部 wrapper 保留 `"$@"`，并使用 `exec` 让退出码和 signal 直接属于真实 Python 进程。
- standalone smoke 已移到 `jobs/qwen_tts/speaker_grid/smoke.sh`。正式 waveform job 将迁移前含义不明的
  base wrapper 改为
  `jobs/wmt19/qwen_tts/speaker_grid/waveform.sh`；LongCat/BiCodec/GLM4 作为同目录 sibling launch variants
  保留。BiCodec BPE 已移为同资源族的
  `jobs/wmt19/qwen_tts/speaker_grid/bpe.sh`。
- `jobs/wmt19_tts/dynamic/moss_longcat_probe.sh` 保留并改调新的 `moss_longcat_probe` module；它是唯一保留
  在 `wmt19_tts` 目录的跨 waveform/tokenizer benchmark。provider-neutral translation speech 与 tokenizer
  job 移到 `jobs/wmt19/translation/speech/`；现有 Qwen wrapper 可保留为显式 `--provider qwen` 的 launch
  variant，但调用中立 Python 入口。
- `jobs/env.sh` 继续是唯一共享入口；`jobs/_locations/profile.sh` 只 dispatch private hooks，Fudan 物理
  runtime/mirror/root 默认值只存在于 `fudan.sh`。US/HZ 未实现时不创建空 shell 文件；实现时按同一 hook
  contract 注册。location profile 不持有项目训练 launcher、设备 mask 或某个 Python workflow 的 batch 参数。
- 迁移同批更新 `jobs/README.md`、`docs/structure.md`、`docs/dev-env.md`、
  `docs/datasets/wmt19/qwen_tts.md` 和所有命令示例；旧 wrapper/module path 不保留兼容转发，避免继续形成
  两套入口。

## Target Layout

```text
src/zhuyin/
  _audio_tokenizer_bindings.py
  tokenizers/audio_bpe.py
  datasets/wmt19/
    __init__.py
    _qwen_speaker_grid.py

scripts/
  _io.py
  _telemetry.py
  qwen_tts/speaker_grid_smoke.py
  wmt19/
    translation_speech.py
    translation_speech_tokenizer.py
    qwen_tts/
      speaker_grid.py
      tokenizer.py
      bpe.py
      migrate_speaker_grid_lang.py
      speaker_grid_selection.py
  wmt19_tts/moss_longcat_probe.py

jobs/
  env.sh
  _locations/{profile,fudan}.sh
  qwen_tts/speaker_grid/smoke.sh
  wmt19/qwen_tts/speaker_grid/{waveform,longcat,bicodec,glm4,bpe}.sh
  wmt19/translation/speech/{produce,tokenize,audit}.sh
  wmt19_tts/dynamic/moss_longcat_probe.sh
```

该树只展示本轮会迁移或新建的关键边界；未列出的 filter、translation、Common Voice 和 observer 入口按各节
结论保留。目录表达资源所有权，文件名只补充当前目录尚未表达的 stage/variant，不再重复 `wmt19_` 或用
`base`、`dynamic_view`、`speech` 这类无法单独判断职责的名称。

## Implemented Migration Order

1. 先完成不跨仓库的契约收敛：让 `WMT19.spec` 成为唯一 source identity，区分 filter
   policy/stage，冻结 Qwen lineage、统一 resource binding、严格 language/view 校验、复用现有
   音频 loader并收窄公开导出；删除 `_compat.py`，固定二级 package facade，并将 Qwen speaker-grid 迁移为
   WMT19 facade 的显式逻辑入口；translation 使用单一 direction/source binding，同时保持运行中
   store 的所有 identity 和路径不变；删除无调用方的旧 `anydataset_store/longcat_view.py` 及其浅层测试和
   structure 条目，不保留兼容入口。同时固定 private runtime resolver 的 entry key、resolution order 和
   status 零设备解析契约，先把现有实现登记为 base binding，不在此步改变输出。
2. 确认跨项目调用方后删除未接入生产链的 `translation_seed.py`；将 manifest
   写入/copy/migration 移到对应 workflow，并保证验证后原子发布。
3. 在 workspace 内先修正 selection canonical JSON，并停止扩展旧 `IndexSelection`/
   `SpeakerAudioGrid` 耦合；物理 snapshot 替换要等 AnyDataset logical universe identity 可用。
4. 按已确认方案修改 AnyDataset：让 machine-translation read/status 不需要 fake provider；为
   `QualityChain` 增加 final/reviewable reject 与显式 review authority，为 `ChineseGEC`、
   `TextAcceptability` 增加 pinned batched inference，公开稳定 text/pair inspection 并增加 batched
   Bicleaner AI scorer；增加 `FilterStage`/`FilterPipeline` 并收敛 `Selection`/`SelectionView` 和 `sample_id`
   rebase，补 grouped metadata selection primitive；让 audio-tokenizer provider 消费结构化 stream spec，
   增加 pinned provider descriptor/factory 和通用 `MaterializedViewBinding`；增加 CoVoST 2/LibriTTS preset、
   canonical waveform duration、可 pickle duration predicate/composition 和
   事务化 item-metadata patch primitive；另增加通用 waveform-to-file provider/encoder，并让 MOSS、Spark、
   CosyVoice 通过统一 source-reference backend 协议组合。
5. 按已确认方案修改 AnyTrain：暴露 Qwen TTS 使用的真实 prompt/token cost，并为 pinned BiCodec/GLM4
   backend 提供带 identity 的静态 planning-cost estimator。
6. 将 `bicodec_costs.py` 收敛为 Common Voice 通用 audio-tokenizer cost workflow，改读公开
   `AudioView.FILE` 并发布带 source/order/estimator identity 的 versioned sidecar；暂不增加 AnyDataset
   persistent cost catalog。
7. 修正 `bicodec_global.py` 的 identity-preserving map adapter、严格 provenance 和显式 sidecar policy；
   使用当前 canonical BiCodec binding，不引入通用 store-migration framework。
8. 用 AnyDataset metadata patch primitive 收敛 duration/lang 迁移；新 tokenizer view 保留真实 source
   duration，旧 view 按 sample id 从 waveform/source store 回填，不再按 codec nominal rate 猜测。
9. 将 CoVoST 2/LibriTTS 公开入口迁移为 frozen workspace resource，并删除 `online.py`；代码与对应 dataset
   文档同批更新，不保留暴露 HF 物理参数的旧示例。
10. 将四个 BPE artifact 模块收敛为 `zhuyin.tokenizers.audio_bpe.Artifact`；先显式迁移并验收现有
   LongCat/BiCodec manifest，再切换 loader、训练 workflow、`AUDIO_BPE_HOME` 和文档，不保留任意路径
   loader 或旧环境变量 fallback。
11. 在保持 Observatory schema-v1/CLI/asset paths 不变的前提下分层 materialized asset catalog 和 observer，
   修复资源关闭、纯 resolve 和 GLM4 preview；catalog 明确装配且不依赖 import 顺序，并通过统一
   `Artifact` 注册已发布 BPE 变体。
12. 先迁移正式 WMT19 speaker-grid producer、standalone smoke、language metadata migration 和
   duration selection：保留历史 waveform/tokenizer store 的路径、manifest、provider/input id 可读，
   新发布使用完整 source/provider/output identity 和原子 manifest；确认 parity 后删除 `speech.py` 的
   两个 materialize helper。随后将正式 producer 改名为 `scripts/wmt19/qwen_tts/speaker_grid.py`，把 smoke
   移到 `scripts/qwen_tts/speaker_grid_smoke.py`，同批切换 tests/jobs/docs，不保留旧 module alias。
13. 删除旧 WMT19-TTS IO 工具箱：materializer status 直接使用 shared serializer，通用 report 改用原子
   `scripts/_io.py`；将 telemetry 移到 `_telemetry.py` 并修复 UUID/MIG mask、stop race 和无界内存。最后把
   dynamic probe 改名为 `moss_longcat_probe.py`，补 bounded access、typed device 和可复现报告。
14. 统一全部 shell wrapper 的 `source env -> exec WORKSPACE_PYTHON -> one real module -> "$@"` 形状，按
   Target Layout 移动 smoke/BPE/waveform/translation-speech jobs，移除 runtime alias、冗余 `--devices auto`
   和 shell 重复校验；更新所有 runbook/structure/example path，并用静态检查锁定唯一 env 入口。
15. 最后用统一 binding 收敛 `translation_speech.py` 和 `synthesis.py` 的 provider 分支，迁移测试
   到公开行为。

每一步都先保持现有 store 可读，再决定是否需要 identity 版本升级。输出编码、模型 revision、
reference identity 或 input schema 发生语义变化时必须升级 identity，不能复用旧缓存。

## Non-goals

- 不恢复历史 `$STATIC_HOME/datasets/wmt19_tts` 布局或 fallback。
- 不新增顶层 `zhuyin.datasets` 聚合导出。
- 不用一个大型基类统一 translation、speech、tokenizer 和 grid 资源。
- 不把 WMT19 的 role、lineage、路径或 speaker-grid sidecar schema 放进通用第三方 API。
- 不为了减少文件数量，把 provider-specific 推理重新塞回 workspace。
- 不为 US/HZ 编造物理 home、mirror、runtime 或设备默认值；placeholder 缺少配置时保持明确失败。
- 不把 batch、worker、prefetch、设备序号或 location 写入 semantic identity，也不建立覆盖所有 workflow
  参数的万能 profile/config 基类。

## Review Baseline

本轮已为全部条目补齐 focused regression，并通过 AnyTrain、AnyDataset 和 workspace 全量 gate。
以下列表保留为设计验收基线，而不是重复的 TODO 清单：

- 资源直接使用 pinned implementation；测试或专用调用只通过显式 factory/bind 注入。status/ready 不解析
  设备或导入模型，语义变化不能沿用旧 provider/content identity。
- `LOCATION=fudan/us/hz` 均能被统一入口解析；US/HZ 在显式 homes 下可使用中立 runtime，缺少 homes 时
  fail-fast，不回退 Fudan。job/env/profile 不设置设备 mask。
- `device="auto"` 在 N 张可见 GPU 上产生 N 个单卡 worker，显式单设备只产生一个；所有 Qwen producer
  不再接受 `device-map`，wrapper 不传冗余 auto 或创建自己的 device list。
- 同一个 Qwen speech view 不随环境变量后续变化而改变 lineage。
- 根包不聚合具体资源；`zhuyin.datasets.wmt19` 显式导出稳定 WMT19 resource/return types，Qwen
  speaker-grid 只通过 `qwen_speaker_grid()` 二级入口公开，导入不触发 asset 注册副作用。
- 标准库 `StrEnum` 迁移后 `Location`、WMT19 `Filter` 和 `SpeakerGridTokenizer` 的 value/string/JSON/CLI
  行为逐字不变。
- waveform、LongCat、BiCodec 和 GLM4 resource 与 `AudioView` 一一对应。
- file audio 同时覆盖 path 和 `FileBytes`。
- source/target cell 的 `TextMeta.LANG` 与 manifest role 对应。
- provider identity 对 model revision、reference id 和 Opus 参数敏感，对机器绝对路径不敏感。
- `WMT19().load()` 是唯一 raw source load 语义；任何 resource load 都不隐式运行 filter
  predicate 或下载 filter 模型。
- `MODEL_V1` policy 始终解析为 lightweight + model-v1 两个 ordered stages，stage factory 不再
  冒充完整 policy；policy identity 变化会选择新 cache/catalog。
- 等价 WMT19 source options 得到相同 `spec.id`，operational load options 不改变 identity，
  duplicate/reserved options 在构造资源时失败。
- translation 的非法/绝对/path-traversal split 在任何目录或 catalog 写入前失败；合法 split 的
  source identity 与 pinned WMT19 spec 一致且无手写 slug 碰撞。
- translation read/status 不实例化 backend；只有 produce path 要求 provider factory。
- model-v1 的两个 quality child 都执行真正的单次 batch inference；revision、token limits、GEC
  deterministic options、flags、metrics 和 accept/review/reject 转移与既有 generation 完全兼容。
- model-v2 的 shared inspection 与现有 audited numeric/placeholder/text facts 一致；hard row 不执行
  Bicleaner，其他 row 每 batch 只调用一次 pinned en-zh scorer，最终 label/flags/compact metrics 与旧
  generation 一致。
- `QualityChain` 只有显式授权的后置规则能把 reviewable reject 提升成 review；final reject 保持 reject，
  batch 中对应 row 不再进入后续 predicate，且 metrics 能区分 transition 与 skipped rule。
- shared filter pipeline 在完整 universe 上读取每个 committed decision stage，只在返回边界应用 ordered
  intersection；失败时不生产 decisions、不泄漏资源，source/speech/tokenized 三类资源行为一致。
- 真实 AnyTrain `AudioCodeSpec` 可直接通过 AnyDataset provider 生成与显式 `AudioView` 一致的 frame、
  semantic/acoustic 或 semantic/global payload；旧扁平 fake 不再是唯一 contract test，既有
  `audio-tokenizer-v1:*` identity 保持不变。
- 默认 `audio_bpe.Artifact()` 解析并加载当前 LongCat semantic 100k artifact；LongCat/BiCodec 物理路径和
  observer schema-v1 asset path 不变，manifest/source/trainer/codebook 任一 drift 都在返回 `CodecBPE` 前
  明确失败，state format/path/byte count/SHA-256 均在 AnyTrain loader 前校验，`AUDIO_BPE_HOME` 与显式
  root/default root 的优先级一致。
- Common Voice 连续 `.filter()` 按声明顺序组合全部 committed stages；path-independent
  `common-voice-v1:*` identity 在改用 workspace 私有 `_identity.semantic_id()` 后逐字不变，并拒绝
  非有限 JSON number。
- Common Voice BiCodec/GLM4 cost workflow 不读取 preset 私有 raw-row 字段；sidecar 绑定 logical source、
  ordered rows、sample count 和 AnyTrain estimator identity，任一不一致均在 producer 启动前失败。
- BiCodec store migration 对非默认 inherited sample id 保持逐行一致，不猜测缺失 provenance，发布的
  provider identity 与 canonical binding 一致，未知 sidecar 和 snapshot selection 均执行显式 policy。
- metadata patch 失败不改变原 sample manifest；duration rebase 验证 source identity 和逐行 sample id，
  tokenizer store 的 `AudioMeta.DURATION` 与真实 source 秒数一致且不来自 nominal codec frame rate。
- asset observe/preview 所有 open resource 在成功和失败路径都关闭；resolve 不打开 dataset；GLM4 frame
  preview 可用，且 Observatory 消费的 schema-v1 JSON、asset paths 和 CLI 与重构前一致。
- selection canonical JSON 对 mapping 插入顺序不敏感，并拒绝 `NaN`/infinity。
- 同一 source membership 可在 lineage 和 grid identity 一致的 waveform/tokenizer view 间 rebase；
  不一致时明确失败。
- 正式 Qwen speaker-grid producer 的 materialize/status/resume 共享同一 source snapshot；manifest 的
  sample-id、role、speaker 顺序、provider/output identity 和 row count 逐项一致，ready shortcut 不跳过
  provenance 校验；旧 store 仍可按原路径和旧 id 读取。
- standalone Qwen smoke 不删除任意已有目录、不与生产 lineage 共用 manifest，WAV 导出和 grid/resource
  在成功与异常路径都关闭；language migration 使用事务化 metadata patch，失败不改变原 manifest。
- MOSS -> LongCat probe 只访问配置的固定前缀，fresh/resume/无进展语义明确，报告包含实际 status/identity/
  topology 且原子发布；任意规模 split 都不构造与 `count * repeats` 成比例的 index 容器。
- `scripts/_io.py` 的 JSON 拒绝非有限数字，写入失败保留旧报告；代码库不存在基于 `.ready` 的 store
  shortcut，也不存在无调用方的通用 metrics preview helper。
- telemetry 对数字 GPU index、GPU UUID、MIG/空 mask 均只观察可见集合，停止时不与 CSV writer 竞争；长跑
  内存与采样次数无关，telemetry 不可用或采样失败不覆盖 workflow 主异常。
- 每个正式 job 只 source 一个 env、exec 一个真实 Python module 并保留 `"$@"`；job 与 script 路径归属符合
  Target Layout，仓库中不再引用删除的 module/wrapper/runtime alias。
