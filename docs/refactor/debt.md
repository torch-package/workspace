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
- R004 已通过私有 WMT19 Qwen resource contract 收口：loader、prepare / codec / migration
  脚本和 jobs wrapper 共用同一组 env/root/variant/manifest 规则。
- Fudan 资产发布边界已记录在 `docs/fdu-assets.md`；历史 prepared-store 资产不再属于 workspace loader 或 workflow 契约。
- 未使用的 runtime entry/capability/location-device override 框架已删除；producer 直接使用 pinned
  factory 和 AnyDataset `resolve_devices()`，读路径不解析设备。
- Translation speech 的 provider-specific 校验、factory、schema、identity 和路径已收敛到
  workspace-private typed provider binding；公开派生链与已发布 store identity 保持不变。
- Store inspection 消费方已统一使用 AnyDataset 公开的 `inspect_store()`，不再依赖私有 store reader。
- Speaker-grid 读取已使用 `AnyDataset.from_store()` 和 `AudioWaveformView`，公开入口只保留
  workspace 的 grid、speaker、language 和 variant 契约。

## Debt Index

当前没有已登记的未完成重构债务。
