# Development Environment

本文只定义 workspace 的共享 runtime、cache 和 `jobs/env.sh` 接口。复旦跨仓库的环境选择与维护原则见
[`../../docs/fdu-remote.md`](../../docs/fdu-remote.md)，已安装环境、机器验证和具体排障记录见
[`fdu-remote.md`](fdu-remote.md)。

依赖版本、冲突闭包和安装/验证入口的唯一事实来源是
[`../environments/default.yaml`](../environments/default.yaml)；每个 location 的 pin 写在
`environments/_locations/<location>.yaml`（例如 [`fudan.yaml`](../environments/_locations/fudan.yaml)）。
profile 总览和使用方式见 [`../environments/README.md`](../environments/README.md)。本文的 runtime family
只描述安装与激活位置，不再决定包版本。

## Scope

- `jobs/env.sh` 是 workspace 唯一共享环境入口，先用纯 shell 解析 `LOCATION`，再选择并激活 Python 环境，最后设置 cache 默认值和分派 location profile。
- `jobs/_locations/fudan.sh` 私有持有 Fudan 的 profile-to-runtime 索引、共享 runtime 校验、checkout 回落和镜像；调用方不直接 source profile。
- `src/zhuyin/env.py` 只做纯路径解析和临时环境上下文，不修改全局 `os.environ`。
- `scripts/`、loader 和普通 job wrapper 不感知服务器名，也不复制环境激活或 cache 派生逻辑。
- 下游项目可以 source `workspace/jobs/env.sh`，但 GPU 选择、训练 launcher 和项目专属路径仍由下游持有。

## Shared Runtime Families

Fudan 的可复用环境直接放在共享 `/mnt` 的 `envs/` 下；路径本身已经属于复旦挂载，不再增加 `fudan` 层。兼容服务器直接激活同一个 prefix：

```text
/mnt/<shared-root>/envs/
  by-profile/
    qwen_translation -> ../py312-cu129-torch/conda
    translation_quality -> ../py312-cu129-translation-quality/conda
    qwen_torch -> ../py312-cu129-torch/conda
  py39-cu121/
    conda/
  py312-cu124/
    conda/
  py312-cu129/
    venv/
  py312-cu129-moss-tts/
    conda/
```

共享环境目录按 Python 和 CUDA runtime 分类，Python 在前、CUDA 在后；具体内容必须关联一个
environment runtime ID。多个兼容 profile 可以指向同一 runtime：

- `py*`：Python minor 版本，例如 `py312`。
- `cu*`：用户态 CUDA runtime ABI，例如 `cu129`；不是服务器 driver 版本。
- Torch、TensorFlow、Transformers 和业务包版本属于 runtime 内容，由环境 registry 记录，不进入默认目录名。
- GPU 型号和 `sm*` 只记录兼容性验证结果，不作为环境分类维度。
- 只有依赖确实冲突时才增加用途后缀，例如 `py312-cu129-moss-tts` 和
  `py312-cu129-translation-quality`。Bicleaner 3.6 的 NumPy `<2` 与 Spark-TTS 的
  NumPy `>=2.2.3` 是明确冲突；除此之外不为共享 runtime 中的每个 profile 重复创建 prefix。

共享 prefix 或其明确记录的 overlay closure 必须完整位于共享 `/mnt`：Python、脚本 shebang、动态库和 CUDA 用户态依赖不能指向创建服务器的 `/home`。登记新环境前，至少在另一台兼容服务器验证 `sys.executable`、关键包版本、import 和真实 GPU 路径。

如果 `/mnt` I/O 成为瓶颈，可以把同一 family 同步到本机 SSD 或 job scratch；本地副本仍保留相同的 family 身份，调用方不能依赖 hostname 或临时物理路径。

## Activation Contract

`LOCATION` 的 marker 推断和导出发生在 runtime 选择与 Conda 激活之前。该步骤不调用 Python，
因此 location profile 可以决定应使用本地环境还是共享 `/mnt` prefix；Python 激活后才解析
`STATIC_HOME`、`DYNAMIC_HOME` 和依赖 Python 模块的资源默认值。

`jobs/env.sh` 在本地未指定环境时默认使用 `py312`。Fudan 没有跨 profile 的隐式默认
family。profile-bound wrapper 会先设置 `WORKSPACE_PROFILE_ID`，随后由 Fudan location profile
通过 location 文档声明的 `by-profile/<id>` 索引解析精确 runtime prefix（具体 prefix 记录在 `docs/fdu-remote.md`）：

```text
LOCATION / WORKSPACE_PROFILE_ID
  -> location-owned by-profile symlink
  -> exact .../conda or .../venv prefix
  -> Conda activation when applicable
  -> manifest validation with the active Python
```

每个 `by-profile/<id>` 必须是 symlink，且直接指向带 `bin/python` 的 Conda 或 venv prefix，
不能指向 family 根目录。缺失、断链、同时像 Conda 和 venv，或没有可执行 Python 都在 Conda
激活前 fail-fast。索引只表达部署位置；依赖闭包仍以 registry 和 prefix manifest 为准。

- `LOCATION` 描述 location profile，不描述某台服务器。已声明的 location 是 `fudan`（共享 `/mnt` 根）和 `local`（工作站，声明自己的 static/dynamic homes）；`hz` 是空占位。
- 未显式设置 `LOCATION` 时按 marker 推断：先匹配集群 location（`hz`、`fudan`），都不匹配时回退到 `local`；本地机器因此使用 `local.yaml` 自己的 roots，不会静默落到集群挂载。显式 `STATIC_HOME` / `DYNAMIC_HOME` 仍然优先。
- 所有 runtime/path override 必须在首次 source `jobs/env.sh` 前设置。同一 shell 后续重复 source 不重新配置 runtime；允许把 `WORKSPACE_PROFILE_ID` 切到当前 manifest 列出的同 runtime profile。
- 显式 `LOCATION=fudan` 表示提交到 Fudan 共享 runtime，必须满足上述共享 prefix 契约；显式设置的本地 `STATIC_HOME` 或 `DYNAMIC_HOME` 不会把它降级成本地 runtime。
- `LOCATION=local` 没有共享 runtime profile，`jobs/env.sh` 直接使用本地 `py312`；这也是未匹配到任何集群 marker 时的默认行为。
- profile-bound Fudan job 默认不需要传 `WORKSPACE_CONDA_ENV` 或 `WORKSPACE_PYTHON`。维护、迁移和
  尚未发布索引的环境仍可显式选择 runtime；Conda 使用共享 `/mnt` 完整 prefix，组合式 venv
  同时设置 `WORKSPACE_SKIP_CONDA_ACTIVATE=1` 和共享 `/mnt` 下的 `WORKSPACE_PYTHON`。
- 共享 Fudan 节点可能只发布完整 Conda prefix 而不在非交互 shell 提供 `conda` CLI；对已通过
  profile manifest 校验的 Conda prefix，`jobs/env.sh` 会自动退化为该 prefix 的 direct Python，
  不要求调用方手工设置 `WORKSPACE_SKIP_CONDA_ACTIVATE`。
- 没有 `WORKSPACE_PROFILE_ID` 的 Fudan 通用交互式任务无法查索引，仍必须显式选择 runtime。
- `WORKSPACE_ENV_HOME` 是 runtime family 的 cache home；未显式设置时从共享 Conda/venv runtime 路径推导，本地短名环境则使用 `$DYNAMIC_HOME/envs/$WORKSPACE_CONDA_ENV`。
- `WORKSPACE_PROFILE_ID` 对通用交互式使用可选，但 profile-bound workflow job 必须设置。Python
  激活后，`jobs/env.sh` 会将 `<sys.prefix>/.workspace-environment.json` 与 registry 比对；schema 2
  manifest 的 runtime、supported profiles、kind 或 Python executable 不同都会 fail-fast。schema 1
  单 profile manifest 仍用于兼容已发布旧 prefix。同一 prefix 只能声明同 runtime profile，不能冒充
  冲突 runtime，也不要在 wrapper 中修补依赖。
- `HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE` 默认从 `${STATIC_HOME}/huggingface` 派生（跨 env
  共享，避免每个环境重复下载）；`ANYTRAIN_HOME` 和 `TORCH_HOME` 默认从 `WORKSPACE_ENV_HOME` 派生。
- `MODELS_HOME` 是 workspace 已发布、不可变 model artifact 的可选根；未设置时为
  `$STATIC_HOME/models`。Hub 下载 cache 仍属于 `HF_HOME`，不能把 `HF_HOME` 当作 ready artifact
  目录。显式模型 path 也必须带匹配的 `.workspace-model.json`，不会接受裸 snapshot。
- `$ANYTRAIN_HOME/workspace-model-runtime` 只保存依赖运行时生成的派生模型配置。目前 LongCat
  的 YAML 和 checkpoint symlink 放在这里；原始 `$MODELS_HOME` artifact 不得被 loader 改写。
- `ANYDATASET_HOME` 默认指向 `$STATIC_HOME/anydataset`，用于复用稳定的 prepare、filter 和 cache 产物。
- `ZHUYIN_STORE_MIRROR_HOME` 是可选的本地镜像根：设置后 token view 在读取前把 store 的 manifest
  元数据镜像到本地（`shards/` 负载仍符号链接回源 store），用于规避在 NFS 上读 parquet 的瞬时损坏；
  未设置时完全惰性，不改变任何读取路径，也不影响写入与 `open_live()`。
- `zhuyin.env.filter_cache_roots()` 是观察工具读取 filter generation 的 source-owned 根列表；
  `ANYDATASET_HOME` 仍是唯一规范写入根，列表中的后续路径不参与普通 AnyDataset 加载或发布。
- job wrapper 不设置 `CUDA_VISIBLE_DEVICES`。已有值视为调度器或当前 shell 给出的可见范围；
  未设置时，`device="auto"` 通过 PyTorch 探测整机可见 GPU。
- GPU-backed workspace producer 默认使用 `device="auto"`。多张可见 GPU 时，AnyDataset
  默认每张卡启动一个 spawn worker；每个 worker 只继承自己的物理卡并使用本地 `cuda:0`。
- 下游项目只 source 自己的 `jobs/env.sh`，由它组合本项目入口；不需要再设置一套设备环境。

## Maintenance

- 新建或维护环境时，先从 `environments/default.yaml` 或当前 location 的
  `environments/_locations/<location>.yaml` 选择 profile，再调用对应
  `environments/profiles/<id>/install.sh /absolute/path/to/python`。`LOCATION` 选择 overlay 并决定 prefix
  所在位置，不能改变 runtime 中的依赖版本；该入口安装的是合并后 profile 引用的完整 runtime closure。
- location overlay 的 `runtimes` / `profiles` 是按 entry id 组织的 mapping：同 id entry 逐字段合并到
  default，`requirements`、`conda_requirements`、`no_build_isolation_requirements`、`anytrain_extras`、
  `anytrain_contracts`、`source_trees`、`external_sources` 等 list 字段整体替换而不是拼接；default 中不存在
  的 id 表示 location-only entry，必须自带全部必填字段。location 专属 pin 只写进 location 文件，不写进共享
  default；registry 在合并后统一校验，坏 overlay 会像坏 default 一样明确报错。
- verifier 成功并完成跨机器验证后，location maintainer 才把该 runtime 的各个
  `by-profile/<id>` 发布或原子切换到同一精确 prefix。不能把索引指向缺少匹配 manifest 的历史
  combined runtime。
- WMT19 当前主线使用 `qwen_translation` 生成翻译、`translation_quality` 生成 model-v2 decision、
  `vllm_omni` 生成 Qwen `cycle_v3` paired speech、`speech_quality` 发布 waveform quality decision，
  再使用 `longcat`/`bicodec`/`dac`/`glm4` 生成 tokenizer view。`qwen_torch` 只用于显式
  `cycle_v2` rollback 或历史 lineage，`cosyvoice_vllm` 已 retired；MOSS 使用 `moss_torch`。完整阶段
  矩阵和 decision/tokenizer 边界见 [`../WORKFLOW.md`](../WORKFLOW.md)。
- 安装器完成后必须通过 `pip check`、runtime 中声明的全部 AnyTrain contract 和 verifier，并保留 prefix 根下的
  `.workspace-environment.json`；安装后在另一台兼容服务器验证真实 import/GPU 路径。
- 缺少普通依赖也不能原地改变 runtime 核心闭包；先更新 registry、installer、verifier 和说明，再重跑安装。
- 如果依赖冲突，新建独立 runtime 并让对应 profile 引用它；不能在 job wrapper 中临时安装或覆盖。
- job wrapper 不自动 `pip install`，也不静默降级依赖。
- 临时验证可以 fork debug 环境；稳定后再登记为可复用 family。
- 删除旧环境前确认没有活跃 job 或文档引用。

## Boundaries

- runtime family、wheel、pip/conda cache 和可复用编译 cache 放在共享 `envs/`。
- 单次 job 日志、checkpoint、实验中间输出和依赖设备状态的临时文件不放进共享环境目录。
- `src/` 和公开 loader 不写 `/mnt/pami*` 物理路径；具体 prefix 由 job 或环境变量选择。
- 复旦已安装 family、组合式激活命令和 GPU 验证记录只维护在 [`fdu-remote.md`](fdu-remote.md)。
