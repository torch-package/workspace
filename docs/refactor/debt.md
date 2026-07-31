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

- 当前没有发现 P0 级设计债务；脚本 import 边界与 Namespace workflow 边界已完成清理。
- 动态脚本导入已替换为 package import；`tests` / `scripts` / `src` 中未发现 `sys.path.insert` 或 `spec_from_file_location`。
- `scripts/` 业务 workflow 已不再接收或修改 `argparse.Namespace`；Namespace 只保留在 `parse_args()` 与 `config_from_args()` 这类 CLI adapter 边界。
- R003 已通过新 speaker-grid store 契约收口：materialization 写入 `TextMeta.LANG`，loader 使用 `parse_fn` 校验语言 metadata 并解码文件音频，不再手写 dataset wrapper 或调用 `_shuffle`。
- R004 是剩余 Qwen speaker-grid 资源契约债务：先让 loader、prepare 脚本和 jobs 共用同一组 env/root/manifest 常量，再考虑是否调整公开命名。

## Debt Index

| ID | Type | Area | Problem | Risk | Priority | Status | Next Action | Notes |
|---|---|---|---|---|---|---|---|---|
| R004 | Interface | Qwen TTS speaker-grid root contract | speaker-grid 数据根同时散在 loader 环境变量、prepare 脚本默认路径和 jobs 文档里，`WMT19_QWEN_TTS_DATASETS_HOME` / codec root env 的契约没有独立资源模块统一持有。 | 新增 codec 视图或切换默认 variant 时，loader、script、job wrapper 和文档可能出现漂移。 | P2 | pending | 新建或整理一个 Qwen speaker-grid resource contract：集中默认 variant、env 名、root 解析和 manifest 文件名；以当前 speaker-grid 命名为准，不保留旧别名。 | 证据：`wmt19/qwen_tts.py` 的 `SPEAKER_GRID_ROOT_ENV` / `_CODEC_ROOT_ENVS` / `_datasets_root()`，以及 `prepare_wmt19_qwen_tts_speaker_grid.py` 的 `QWEN_TTS_DATASETS_HOME_ENV`。 |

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
