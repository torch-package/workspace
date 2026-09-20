# Workspace

## 默认约定

- 开始前先阅读 `../AGENTS.md` 的默认约定，如果该文件存在；本文件只记录本仓库的补充约定。

## 定位

- `workspace` 提供可复用的加载入口，用来直接拿到已经处理好的逻辑对象，包括但不限于数据集、模型和实验中反复使用的资源。
- 这里隐藏跨项目调用、路径查找、缓存位置和第三方库适配细节；调用方应只关心入口函数的参数和返回对象。
- `workspace` 依赖 `third_party/` 中的通用能力，不复制或内嵌 `third_party/` 的内部实现。
- 每个 `third_party/<project>` 只有一个代码事实来源：本地 workspace 根下的 `third_party/<project>`；远程开发机只同步到该 location 的 `<DYNAMIC_HOME>/repos/third_party/<project>`，不得为单次任务创建带后缀的隔离 checkout、镜像目录或替代路径。
- 绝对路径只允许出现在 `src/zhuyin/_locations/<location>.yaml` 和同目录 `assets.yaml` 的 location 定义里；下游 job、wrapper、config、docs 和脚本只选择 `LOCATION`（或提交时 override `STATIC_HOME` / `DYNAMIC_HOME`）并使用相对路径或 `asset_root()` 等逻辑入口。
- 远程 job 的 `PYTHONPATH`、editable install、wrapper 和环境准备脚本必须指向该唯一 checkout。远程 workspace checkout 必须通过 Git 同步到本地已提交的 revision；远程 checkout 中已有未提交或未跟踪改动时先停止同步，不通过文件覆盖或第二份目录绕过冲突。该约定同样适用于 `third_party/` 和其他 location 的 checkout。

## 对外接口

- 所有入口都应当有可用默认值。数据集默认路径统一由 `asset_root()` 从逻辑资产声明解析，
  不为单个数据集增加专用 root 环境变量；显式 `root` 只用于标准 store、测试和隔离生产。
  runtime 与 cache 仍按 `docs/dev-env.md` 的共享环境契约解析。
- 外部可见模块最多到第二级，不做顶层聚合导出。

```python
# Do
from zhuyin.datasets.wmt19 import WMT19

# Don't
from zhuyin.datasets import WMT19
from zhuyin import WMT19
```

- WMT19 的公开派生入口由 `WMT19().synthesize(...).tokenize(...)` 表达 source、合成和
  tokenizer view 的对齐关系。历史 `$STATIC_HOME/datasets/wmt19_tts` prepared-store loader、
  selection 和维护 workflow 已删除；新代码不得重新引入独立 `moss_tts` 入口或旧布局 fallback。

- 新增入口时，优先打磨函数签名和返回类型；不要让调用方依赖内部目录结构、临时文件名或第三方对象的隐式副作用。
- 对外入口要明确失败原因。缺少数据、环境变量错误、远程资源不可用时直接抛出清晰异常，不用兼容逻辑静默降级。
- 返回对象应尽量是稳定的逻辑对象；如果必须暴露第三方类型，应在模块文档里说明边界和版本假设。
- 不在公开数据集入口暴露机器名或物理协议 profile；默认物理来源由 loader 根据 location 和逻辑视图私有选择，显式 `root` 表示标准 store。

## 目录约定

- `src/` 存加载入口和轻量适配逻辑，只负责提供已经处理好的具体逻辑对象、路径解析和稳定返回契约。
- `src/zhuyin/datasets/` 存数据集相关入口；新增数据集按对象或任务建子模块。
- `scripts/` 提供可复用的构建、过滤、格式转换和模型推理 workflow。目录和命名应尽量与 `src/zhuyin/datasets/` 的资源族对称；例如 WMT19 动态视图 workflow 放在 `scripts/wmt19_tts/`，独立 Qwen TTS smoke workflow 放在 `scripts/qwen_tts/`，WMT19 派生的 Qwen TTS speaker-grid、tokenizer 和 BPE workflow 放在 `scripts/wmt19/qwen_tts/`。无法对应单一 `src` 资源族的跨资源 store 维护、schema/metadata 迁移和兼容修补逻辑，统一放进单独的 `scripts/anydataset_store/` 模块，不散落在资源族入口里。脚本应可传参、模块化并复用 `src` 入口拿到具体对象，不写 location 专属路径、镜像或 GPU 选择逻辑。
- `jobs/` 存 location-neutral 可提交任务，按逻辑对象、处理阶段和运行变体组织，不镜像 Python 脚本名；location 只定义路径 prefix；`jobs/env.sh` 是唯一共享环境入口，根据 `LOCATION` 激活环境、定义缓存、镜像和 workspace-owned 资源默认值；GPU 分配由调度器或提交命令负责，训练 launcher 和项目专属模型路径由具体项目持有；shell wrapper 从任意目录深度定位并 source 该入口，只调用一个真实 Python 入口，命令末尾保留 `"$@"`。
- 下游 wrapper 和交互式调用只 source 本项目的 `jobs/env.sh`，由项目 env 组合 `workspace/jobs/env.sh`；不得同时 source 两层 env、location 脚本或其他环境入口。环境和缓存的物理路径由 env 入口统一解析；数据集只使用 `asset_root()` 解析出的逻辑路径或公开 API 的显式 `root`，不在 wrapper 中增加数据集专用环境变量、硬编码 location 路径或拼接物理挂载。
- `notebooks/` 存交互式调试，目录和命名尽量与 `src/` 对称。
    1. 不要通过sys.path.insert加载包，而是应该在环境里安装。
- 大文件、中间输出和临时检查结果不要放进该目录；调试输出统一放到顶层 `debug/`。

## 实现约定

- 每个对外模块都要有模块文档，说明它提供的能力、输入输出和边界，不只记录内部实现步骤。
- 加载入口只在本层处理加载、路径、缓存和对象组装；构建、过滤、物化和报告规则放在 `scripts/` 的 workflow/helper 中。
- 通用数据结构、读写协议和可复用算法优先放在 `third_party/`；仍然依赖本工作区对象命名、路径契约或资产布局的逻辑留在 `scripts/`。
- `location()`、`static_home()`、`dynamic_home()` 和 `datasets_home()` 纯解析并返回值，不修改 `os.environ`；`context()` 只用于确实依赖环境变量的第三方代码或脚本。
- `zhuyin.env` 负责公开解析机器 home 和探测 marker；每个 location 的顶层 home 放在 `src/zhuyin/_locations/<location>.yaml`，跨 location 复用的逻辑资产用 `assets.yaml` 里的 `parent`（`static` / `dynamic`）+ `relative` 声明，代码只通过 `asset_root()` 取物理根，不在资源模块里拼路径；显式 `root` 参数优先于 `STATIC_HOME` / `DYNAMIC_HOME` 环境覆盖，再优先于 YAML 默认。数据集 export、模型 checkpoint 等具体资产路径归对应资源模块，location 差异只改 YAML。
- 资产的数据入口用 `assets.yaml` 的 `entrance`（点分方法名）+ `parameters`（参数名 → 固定值 / `null`）声明：**一类资产共用一个入口**（例如同一份 `Emilia.tokenize` 覆盖 published 与 staging），入口只按参数取数，不在代码里写死自己服务哪一个资产变体；资产身份、`kind` 和版本这类事实在写入时由 manifest / 资产声明记录并读回，入口不硬编码。location 只能覆盖 `parameters`，不能改 `entrance`。
- 不在 `src` 中写大量训练、评测、构建或实验分支逻辑；这些应进入 `scripts/`、具体工程或实验目录。
- 类型提示要覆盖入口参数和返回值。需要避免重 import 时，用 `TYPE_CHECKING` 隔离。
- 发现不属于当前任务所有权的 `third_party/` 或其他工程 `src/` 问题时，先按顶层 `AGENTS.md` 给出推荐方案并确认，不直接越界修改。

## 调试与验证

- 先做能跑通的最小闭环，再补齐生产路径、远程路径和错误信息。
- 新增或修改加载入口时，至少用一个轻量脚本、测试或 notebook 验证默认参数能构造目标对象。
- 涉及 workspace runtime、共享 cache 或 job 环境时，先阅读 `docs/dev-env.md`；涉及本地 Python、代理或跨仓库临时文件约定时，再读顶层 `../docs/dev-env.md`。
- 涉及 workspace 在复旦的 WMT19/Qwen-TTS runbook、GPU 调参或大 store 路径时，先阅读 `docs/fdu-remote.md`；涉及 SSH、代码同步或跨仓库远程约定时，再读顶层 `../docs/fdu-remote.md`。
- 远程 job 默认 fail-fast；是否在失败后保留分配或进入调试 loop，只由目标环境的 `docs/<env>-remote.md` 和明确的调试型 wrapper 约定。
