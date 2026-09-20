# 全仓重构记录

本轮覆盖整个 workspace 的结构与验证边界，接续 [GLM 特征链重构](glm-features.md)。
保留现有工作区及并行任务的改动，没有提交、同步远程 checkout 或操作实际数据。

## 检视范围与取舍

| 范围 | 处理结果 |
| --- | --- |
| env、location YAML、assets、models | 保留已有路径声明、资源目录和轻量工厂边界；修正环境探测文档与注释。 |
| tokenizer / GLM feature stores | 沿用上轮共享 shard writer 和 pair 水位；补充非阻塞维护锁及离线恢复入口。 |
| Emilia、UniST | 生产循环与读取入口分离；重复 BiCodec 解码器构造统一到模型工厂；资源与历史 LongCat workflow 共用。 |
| Common Voice | 既有、经过 source/row/estimator 校验的持久 sidecar 提供只读 `get(index)`；生产入口不再接收序列或回调。 |
| CoVoST2、Seed-TTS | 共享生产心跳、GPU 快照和日志生命周期；脚本通过集中 bridge 取得私有 binding。 |
| WMT19 translation / speech / quality | 使用当前 CostSource 契约；独立生成 prompt cost；不可变 resource 缓存 provider 装配，移除重复代理方法；统一进度事件；发布新的 evaluator 规则版本。 |
| YODAS 与其余 source loaders、StreamingS2TT、分析模块 | 保留已有资源或算法边界；YODAS 等 CLI 共用严格数值校验；通过全仓回归验证。 |
| chunk / virtual-disk | 保留其独立存储职责及并行任务改动，纳入全仓测试；没有把这部分其他任务的修改计作本轮重构成果。 |
| scripts | 13 个 CLI 移除重复数值转换；保留领域约束的专用校验；标准库 `os._exit` 明确作为公开进程生命周期 API。 |
| jobs / environments | 常用权限与 pre-VQ 修复进入 Python workflow；删除锁 inode、硬编码 UID 和直接删除 shard 的旧逻辑移除；GLM 与 Common Voice wrapper 使用逻辑默认值；CUDA smoke 提供真实 Python 入口；Qwen wrapper 不再内嵌依赖探测程序。环境安装器保留自己的 bootstrap 职责。 |
| tests / docs / notebooks | 更新契约测试，增加恢复、锁、sidecar 与错误路径覆盖；修正文档。未批量改写 notebook 或执行其 GPU 单元。 |

不是每个文件都需要修改。模块已有清晰所有权时保留结构，不按行数拆文件，历史实验结果保留原始口径。

## Cost 生成与消费

AnyDataset 的 materializer 接受只读 `CostSource.get(index, timeout=...)`，不再接受 callback 或 tuple。
WMT19 prompt estimator 仅供独立生产 workflow 使用；原来的 `prompt_costs()` 仍返回 estimator，不能直接作为 materializer 的 `costs`。

```bash
python -m scripts.wmt19.costs translation --branch zh-en
python -m scripts.wmt19.translation produce --branch zh-en

python -m scripts.wmt19.costs speech --branch zh-en --provider qwen --follow
# 另一个进程：
python -m scripts.wmt19.translation_speech produce --branch zh-en --provider qwen --max-batch-memory 512
```

两端使用相同的 split、branch、lineage 和 source identity。默认计划位于共享 AnyDataset cost cache 中的
workspace 命名空间；可用生成端 `--output`、消费端 `--costs-file` 显式选择文件。
身份不匹配直接报错；读取不计算 cost。`--follow` 生成新增输入行，消费端遇到缺失行只等待独立发布，
默认最多 30 秒。修改已有 cost prefix 被拒绝；需要改变语义时使用新的身份和计划。
计划是持久 JSON sidecar，内存与文件大小随样本数增长，不是常量内存的海量 cost store。

Common Voice 保持原 sidecar schema，默认文件也按 input identity 放在共享 cost cache：

```bash
python -m scripts.common_voice.bicodec_costs --language zh-CN --tokenizer bicodec
jobs/common_voice/tokenizer/view.sh bicodec
```

本轮转换的 wrapper 每次只启动一个实际 Python workflow；需要先运行独立 cost 生成任务。

## 质量规则版本

当前 AnyTrain 的 Whisper 指标协议是 `anytrain-speech-text-metrics-v2`，与原来的已发布 evaluator identity 不同。
新的 `workspace_speech_quality_v3` 固定当前 evaluator identity，继续校验上游语义漂移。
原 v2 decision 不会被重新标记为 v3；需要使用新规则的资产必须重新生产相应 decisions。
本轮没有修改或重算任何真实 decision store。长度规则仍为 `workspace_speech_length_v1`。

## 维护入口

```bash
python -m scripts.anydataset_store.maintenance permissions --resource emilia-tokenized --tokenizer glm4 --language en
python -m scripts.anydataset_store.maintenance recover-pre-vq --language zh
python -m scripts.anydataset_store.maintenance resume-permissions --resource emilia-tokenized --tokenizer longcat --language en
python -m scripts.anydataset_store.maintenance quarantine-staging --resource unist-reconstructed --tokenizer waveform
```

- 默认根通过资源入口解析；隔离 store 使用 `--root`，需要 staging 的操作同时传 `--staging-dir`。
- 权限修复可显式传 `--uid` / `--gid`，没有机器专属 UID 默认值。保留锁文件 inode，跳过树内 symlink。
- `recover-pre-vq` 取得两侧非阻塞 writer lock，核对共同前缀与 shard 引用，再更新索引水位；不删除 payload。
- resume 修改和 staging 隔离先取得 canonical writer gates；活跃 producer 导致立即失败。
- staging 隔离要求 canonical catalog sealed，移动到同级 quarantine 保留内容，不直接释放数据占用的空间。
- 本轮涉及的旧 trim、权限修复及 cleanup wrapper 保留调用位置，转发到上述 workflow；`clear_zh_glm4_locks.sh` 只修复权限，不删除锁。
- 旧 `EMILIA_*_ROOT`、`UNIST_WAVEFORM_ROOT` 等 wrapper 专用变量在已转换的 GLM job 中改为 CLI `--root`、`--bicodec-root`、`--waveform-root`；日志重定向由提交命令负责。

## 验证

全仓基线为 1104 passed、10 failed、1 skipped，Ruff 通过，类型检查有 2 个错误。
最终验证（py312）：

- workspace 全仓：**1145 passed、1 skipped**；原 10 项失败均已解决。
- Ruff：通过；basedpyright：229 个文件，0 errors / 0 warnings。
- 141 个 jobs/environments shell 文件通过 `bash -n`；9 个修改后的 CLI 入口通过 `--help` 检查。
- AnyTrain shard / GLM feature 定向回归：12 passed、1 skipped。
- `git diff --check`：通过。

新增回归覆盖独立 cost 发布、续写与消费、失败保持原文件、身份不匹配、非法 cost、
pair 水位恢复、活跃 writer 拒绝、payload 保留、权限修复不替换锁、resume 字段保留及 sealed staging 隔离。
跳过项需要 CUDA；测试使用临时 store，没有重跑真实模型 checkpoint，也未启动远程 GPU。
