# Refactor Debt

本文件记录 `workspace` 中“能跑但设计边界还不够干净”的未完成重构债务。已完成事项不要长期保留在这里；稳定设计沉淀到相邻 `docs/`，过程记录交给 git 历史。

## Scope

使用本文件记录：

- Interface debt：公开入口、模块契约、配置面或调用方预期需要调整。
- Boundary debt：逻辑位于错误层级、运行时约束重复、脚本承载了可复用规则。
- Implementation debt：接口稳定但内部实现难维护，可以等下一次触碰时处理。

不要记录实验日志、benchmark 结果、私有路径、远程训练过程、checkpoint 或已完成历史。

## Priority

| Priority | Meaning |
|---|---|
| P0 | 当前阻塞开发、正确性或结果可信度。 |
| P1 | 近期大概率会被触碰，或问题正在扩散到其他模块。 |
| P2 | 可运行且相对稳定，等下次改到该区域时处理。 |
| P3 | 主要是审美问题，不主动排期。 |

## Current Triage

- 当前没有发现 P0 级设计债务；主要问题是脚本 workflow 和 Qwen speaker-grid 资源契约还在扩散。
- R001 是剩余的主要脚本边界债务：Qwen speaker-grid/codec-view、WMT19 codec prepare 和 WMT19 filter 脚本已完成第一轮 typed config；下一步迁移 WMT19 base/LongCat/BPE/longcat-view 入口。
- R004 应跟在 R001 之后处理：先让 loader、prepare 脚本和 jobs 共用同一组 env/root/manifest 常量，再考虑是否调整公开命名。
- R003 涉及 `third_party` dataset shuffle 契约，不应在 workspace 内单独硬改；先补行为测试，再确认 anydataset 是否公开 delegation hook。

## Debt Index

| ID | Type | Area | Problem | Risk | Priority | Status | Next Action | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | Boundary | `scripts/` WMT19/Qwen workflows | 多个 workflow 函数直接接收并修改 `argparse.Namespace`，解析层、默认路径解析、业务执行和 report 配置没有完全分开。 | 新增 job/测试时容易继续复制 Namespace 契约；函数难以作为普通 Python 服务复用。 | P1 | partial | 继续把 WMT19 base/LongCat/BPE/longcat-view 脚本迁移到 typed options；保持 CLI 不变。 | 已修：Qwen speaker-grid 与 codec-view、WMT19 codec prepare、WMT19 speech/translation/chained filter 入口已引入 typed config / typed workflow API。剩余证据：`prepare_wmt19_tts.py` 的 `write_tts_store(args)` / `run_config(args)`，`prepare_wmt19_tts_bpe.py` 的 `run(args)`，`_prepare_wmt19_tts_longcat.py` / `prepare_store_longcat_view.py` 的 `run_config(args)`。 |
| R003 | Boundary | `src/zhuyin/datasets/wmt19/qwen_tts.py` | `_LanguageCells` 为保留 shuffle 行为调用了 `MapStyleABC._shuffle` 私有方法。 | workspace loader 依赖 third_party 私有接口；anydataset 内部方法签名变化会直接破坏公开 loader。 | P1 | pending | 先在 anydataset/公共 dataset 契约里确认是否需要公开 delegation hook；未确认前只在本模块记录，不改 third_party。 | 证据：`_LanguageCells._shuffle(...)` 内部 `yield from self.dataset._shuffle(...)`。 |
| R004 | Interface | Qwen TTS speaker-grid root contract | speaker-grid 数据根同时散在 loader 环境变量、prepare 脚本默认路径和 jobs 文档里，`WMT19_QWEN_TTS_DATASETS_HOME` / codec root env 的契约没有独立资源模块统一持有。 | 新增 codec 视图或切换默认 variant 时，loader、script、job wrapper 和文档可能出现漂移。 | P2 | pending | 新建或整理一个 Qwen speaker-grid resource contract：集中默认 variant、env 名、root 解析和 manifest 文件名；以当前 speaker-grid 命名为准，不保留旧别名。 | 证据：`wmt19/qwen_tts.py` 的 `SPEAKER_GRID_ROOT_ENV` / `_CODEC_ROOT_ENVS` / `_datasets_root()`，以及 `prepare_wmt19_qwen_tts_speaker_grid.py` 的 `QWEN_TTS_DATASETS_HOME_ENV`。 |

## R001 Script Namespace Boundary

### Current Behavior

公开脚本能运行，`main()` 解析 CLI 后把同一个 `argparse.Namespace` 传入 workflow、路径配置、provider options、summary report 和 manifest 写入函数。

### Design Problem

`argparse.Namespace` 是 CLI 解析结果，不是稳定业务契约。剩余脚本层函数仍既读原始 CLI 字段，也在 `prepare_config(args)`、`run_config(args)`、`apply_*_filter(args)` 这类函数中传递派生字段，使调用方难以知道函数真正依赖哪些字段。

### Why Not Now

这些脚本已有测试覆盖且服务当前数据处理流程；直接整体替换会同时影响 WMT19 base/filter/codec/BPE/Qwen 多条路径。

### Target Contract

公开 CLI 文件只负责 argparse 与 `main()`；业务函数接收显式 typed 参数或小型 options mapping，不依赖可变 Namespace。

### Smallest Safe Path

1. 已完成 Qwen speaker-grid/codec-view、WMT19 codec prepare 和 WMT19 filter 脚本的第一轮 typed config / typed workflow API。
2. 保留 `parse_args()` 输出和原脚本直跑路径不变。
3. 下一步迁移 WMT19 base/LongCat/BPE/longcat-view 脚本，复用同样模式。
4. 最后再统一脚本共享 helper 的 package import 约束。

### Acceptance

- `python -m pytest tests/test_wmt19_qwen_tts_speaker_grid.py tests/test_qwen_tts_speaker_grid_script.py`
- `python -m pytest tests/test_wmt19_tts_scripts.py tests/test_wmt19_tts.py`
- `python -m ruff check .`
- `basedpyright`

## R003 Private Third-Party Shuffle Hook

### Current Behavior

`_LanguageCells` 是 workspace 自己的 dataset wrapper，但为了透传底层 map-style dataset 的 shuffle 行为，它重写 `_shuffle()` 并调用 `self.dataset._shuffle(...)`。

### Design Problem

`_shuffle` 是 third_party dataset 的私有方法。workspace 的公开 loader 由此依赖 anydataset 内部实现细节，和“不要跨模块依赖私有方法”的约定冲突。

### Why Not Now

这涉及 third_party 公共 dataset 契约。按照顶层规则，若要改 third_party，需要先给出“本实验封装”与“直接修改 third_party 源码”两种方案并确认。

### Target Contract

shuffle delegation 应该通过 anydataset 的公开接口、组合对象协议或明确 hook 完成；workspace loader 不调用 third_party 私有方法。

### Smallest Safe Path

1. 先记录当前行为测试，覆盖 Qwen grid 在 shuffle/分布式参数下的索引顺序。
2. 与 anydataset 契约确认公开 hook 方案。
3. 在 workspace 中替换 `_shuffle` 私有调用。
4. 保持 `speaker_grid(codec=...)` 的 text-row × speaker 返回契约不变。

### Acceptance

- `python -m pytest tests/test_qwen_tts_speech.py`
- `python -m pytest tests/test_qwen_tts_codec_view.py`
- `python -m ruff check .`
- `basedpyright`

## R004 Qwen Speaker-Grid Resource Contract

### Current Behavior

Qwen speaker-grid waveform/codec root 解析分布在 loader、prepare 脚本和 jobs 文档中。loader 持有 `SPEAKER_GRID_ROOT_ENV`、`_CODEC_ROOT_ENVS`、`DEFAULT_VARIANT` 和 `_DATASETS_HOME_ENV`，prepare 脚本另有 `QWEN_TTS_DATASETS_HOME_ENV` 和 output-dir 默认规则。

### Design Problem

这些都是同一个资源族的对外契约，但当前没有一个单一 owner。新增 codec、修改默认 variant 或迁移 root 时，需要同时记得改 loader、materialization script、jobs wrapper 和文档。

### Why Not Now

当前变量名和路径已经被 jobs 使用；贸然改名会影响远程运行脚本和已有数据布局。

### Target Contract

Qwen speaker-grid 数据族拥有一个集中资源 contract：env 名、默认 variant、root suffix、manifest 文件名和 loader/script 共享的路径解析函数都由同一模块维护。

### Smallest Safe Path

1. 新增内部 resource contract 模块，先只搬常量和纯路径解析。
2. loader 与 prepare 脚本引用同一模块，保持现有 env 名和默认路径。
3. 更新 jobs 文档中的变量说明指向该 contract。
4. 再考虑是否把 codec root env 合并为参数化规则。

### Acceptance

- `python -m pytest tests/test_qwen_tts_speech.py tests/test_qwen_tts_codec_view.py`
- `python -m pytest tests/test_wmt19_qwen_tts_speaker_grid.py tests/test_qwen_tts_speaker_grid_script.py`
- `python -m ruff check .`
- `basedpyright`
