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
- R004 已通过 `zhuyin.datasets.qwen_tts_grid` resource contract 收口：loader、prepare / codec / migration 脚本和 jobs wrapper 共用同一组 env/root/variant/manifest 规则。
- Fudan 资产发布边界已记录在 `docs/fdu-assets.md`；未发布的 filter cache、staging Stable store 和缺失 BPE artifact 不能作为公开 loader 或 archival workflow 的 fallback。

## Debt Index

| ID | Priority | Scope | Issue | Next action |
|---|---|---|---|---|
| R005 | P2 | Asset publication | 历史 prepared-store 的 `speech_translation_v1` selection 尚未发布；远端现状只有 legacy 1k filter cache。该资产不再阻塞公开 `WMT19` 动态链，但会阻塞要求此 revision 的 archival replay。 | 在需要复现实验前重新跑当前 filter，审计 counts/metrics 和 `final.cache_path`，再用 `scripts.wmt19_tts.filter speech-translation --publish-revision speech_translation_v1 --publish-cache-path "$FINAL_CACHE_PATH"` 写入 immutable selection。 |
| R006 | P2 | Asset publication | 历史 prepared-store 的 `stable-1x46656_400bps` canonical sibling 尚未发布；已有 `stable/` 是 legacy native-FSQ 输出，私有 adapter 不应兼容 fallback。该资产不属于公开动态链。 | archival Stable/BPE workflow 需要它时，将 staging 产物推广到 canonical root，或重新运行 `scripts.wmt19_tts.codec_view stable`。 |
| R007 | P2 | Asset publication | Stable Codec BPE 文档和 tokenizer namespace 期望 `stable_codec/vocab_100k_minfreq_0_maxlen_none_codes_46656`，远端当前只确认 LongCat BPE artifacts。 | canonical Stable store 发布后训练并发布 Stable Codec BPE artifact。 |
