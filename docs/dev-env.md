# Development Environment

这份文档定义 workspace 的开发环境、共享缓存和可提交 job 的 runtime 约定。目标是让调用方只关心逻辑入口和环境变量，不把服务器名、物理挂载路径或临时缓存布局写进 `src/`、公开脚本或普通 job wrapper。

## Scope

- `jobs/env.sh` 是 workspace 唯一共享环境入口，负责解析 `LOCATION`、激活 Python 环境、设置 cache 默认值和 location-wide 资源根。
- `src/zhuyin/env.py` 只做纯路径解析和临时环境上下文，不修改全局 `os.environ`。
- `scripts/` 和数据集 loader 不直接感知具体服务器、GPU 可见性或物理协议 profile。
- 下游项目可以组合 `workspace/jobs/env.sh`，但 GPU 选择、训练 launcher 和项目专属模型路径由下游项目自己的 job wrapper 持有。

## Shared /mnt Environments

Fudan 的代码 checkout、稳定资产和可复用 runtime 资产应优先放在共享 `/mnt` 树下，而不是落到单台服务器的本地 home。共享环境可以减少重复安装和缓存漂移，但目录命名应表达“运行能力 / ABI 组合”，不要表达 hostname。

推荐共享的资产包括：

- conda / micromamba 环境。
- Python wheel、pip、conda package cache。
- Hugging Face、torch hub、anytrain 等模型和数据缓存。
- 可复用的编译产物 cache，例如 torch extension / triton cache。

不建议共享的资产包括：

- 单次 job 的日志、checkpoint 临时副本和中间 debug 输出。
- 会被频繁原地写入的实验目录。
- 依赖单台机器设备状态的临时文件。

Workspace 专属的 Fudan 运行细节、Qwen-TTS/WMT19 大 store 路径和 GPU 调参记录放在
[fdu-remote.md](fdu-remote.md)。本文只保留跨 job 的 runtime、环境 family 和 cache 约定；
顶层 `../../docs/fdu-remote.md` 只保留跨仓库 SSH、代码同步和远程通用约定。

## Environment Families

共享环境按 CUDA、Python、框架版本和 GPU capability 分类。不要按 `pami201`、`pami202` 这类服务器名分类，因为机器更换显卡、驱动或挂载后会形成路径债务。

推荐命名：

```text
/mnt/<shared-root>/envs/
  fudan/
    cuda-12.1/
      py310-torch2.6-sm80/
      py310-torch2.6-sm86/
    cuda-12.4/
      py311-torch2.7-sm89/
```

命名维度：

- `cuda-*`：运行时 CUDA ABI，例如 `cuda-12.1`、`cuda-12.4`。
- `py*`：Python minor 版本，例如 `py310`、`py311`、`py312`。
- `torch*` 或其他框架版本：例如 `torch2.6`、`torch2.7`。
- `sm*`：目标 GPU compute capability；多类 GPU 共享时使用最低兼容 capability，或显式拆出多个环境。

如果两个环境只因服务器名不同而依赖集合相同，应合并为同一个 capability family。如果两个服务器同名 location 但 CUDA 或 GPU ABI 不同，应拆成不同 family。

目录位于共享 `/mnt` 还不等于环境可跨服务器使用。发布或登记共享环境前还要检查：

- conda prefix 自带的 Python，或 venv 的 `bin/python` 最终解析到共享 `/mnt`，不能软链到某台机器的 `/home/.../python`。
- `pyvenv.cfg` 的 `home`、脚本 shebang 和动态库搜索路径不能依赖创建环境的 host-local 路径。
- GPU runtime 需要的 CUDA / cuDNN 等用户态库也必须来自共享 prefix，或由激活命令显式加入 `LD_LIBRARY_PATH`。
- 至少在一台不是环境创建机的服务器上检查 `sys.executable`、关键包版本和框架可见的 GPU 列表。

如果已有环境只是可复用的 site-packages overlay，而它的 interpreter 不可移植，可以临时与另一个共享 base interpreter 组合使用；这类组合必须在下文记录完整激活方式，不能直接执行失效的 `venv/bin/python`。后续重建时应发布一个 interpreter、依赖和动态库闭包都在 `/mnt` 的新 family，不原地修补已发布目录。

## Activation Contract

`jobs/env.sh` 默认读取 `WORKSPACE_CONDA_ENV` 并执行 `conda activate`。调用方可以用环境变量覆盖具体环境，但不要在普通 wrapper 中写死服务器名：

```bash
LOCATION=fudan \
WORKSPACE_CONDA_ENV=/mnt/<shared-root>/env/fudan/cuda-12.4/py312-torch2.7-sm89/conda \
WORKSPACE_ENV_HOME=/mnt/<shared-root>/env/fudan/cuda-12.4/py312-torch2.7-sm89 \
jobs/wmt19_tts/codec/longcat.sh
```

约定：

- `LOCATION` 描述 location profile，不描述某台机器。
- `WORKSPACE_CONDA_ENV` 是传给 `conda activate` 的名称或 prefix。共享环境优先使用 `/mnt` 下的完整 prefix；`py312` 这类短名只适用于已经确认各服务器同名环境一致的情况。
- `WORKSPACE_ENV_HOME` 是该环境对应的 cache home；默认值为 `$DYNAMIC_HOME/env/$WORKSPACE_CONDA_ENV`。
- `HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE`、`ANYTRAIN_HOME` 和 `TORCH_HOME` 默认从 `WORKSPACE_ENV_HOME` 派生。
- `ANYDATASET_HOME` 默认指向 `$STATIC_HOME/anydataset`，用于跨机器复用稳定数据源
  prepare/filter/cache；可通过环境变量显式覆盖。
- job wrapper 可以选择 `CUDA_VISIBLE_DEVICES`，但不应根据 hostname 选择 conda env。

如果共享 `/mnt` I/O 成为瓶颈，优先共享 package/cache 源，然后把实际环境同步到本机 SSD 或 job scratch 再激活本地副本。同步后的本地环境仍应保留同一个 capability family 名称，避免调用方依赖物理位置。

## Mutation Policy

共享环境应按不可变版本管理：

- 新环境用新目录或新 tag 发布，不在已被 job 依赖的环境里原地升级核心包。
- 安装依赖后记录 lock、export 或构建命令，至少保留 Python、CUDA、PyTorch 和关键第三方包版本。
- 多人共用的环境不要在 job wrapper 中自动 `pip install`。
- 临时验证可以 fork 一个 debug 环境，验证通过后再发布成稳定 family。
- 删除旧环境前先确认没有活跃 job 或文档引用。

## Installed WMT19 Filter Environment

Fudan shared `/mnt` 已有 WMT19 `model_v2` 过滤所需的 Bicleaner runtime：

```text
/mnt/pami201/zhuyin/dynamic/env/fudan/cuda-12.9/py312-tf2.20-bicleaner3.6-sm86
```

Runtime 版本为 Python 3.12.12、TensorFlow 2.20.0、Bicleaner AI 3.6、
`tf_keras 2.20.1`、Transformers 4.57.3 和 Hugging Face Hub 0.36.2。family
内包含固定 `bitextor/bicleaner-ai-full-en-zh` checkpoint cache；venv interpreter
解析到下面的 shared base，而不是任何服务器的 `/home`：

```text
/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.9/py312-torch2.9-moss-tts-tf5-sm89/conda/bin/python
```

2026-08-06 已在 `125` 的 6 张 RTX 3090（`sm86`）上验证 TensorFlow 能看到全部
6 张 GPU，并完成单条 Bicleaner GPU 真实推理。激活方式：

```bash
BASE=/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.9/py312-torch2.9-moss-tts-tf5-sm89/conda
FAMILY=/mnt/pami201/zhuyin/dynamic/env/fudan/cuda-12.9/py312-tf2.20-bicleaner3.6-sm86
NVIDIA_LIBS="$(find "$BASE/lib/python3.12/site-packages/nvidia" \
  -mindepth 2 -maxdepth 2 -type d -name lib | paste -sd:)"

export LOCATION=fudan
export WORKSPACE_SKIP_CONDA_ACTIVATE=1
export WORKSPACE_PYTHON="$FAMILY/venv/bin/python"
export WORKSPACE_ENV_HOME="$FAMILY"
export TF_USE_LEGACY_KERAS=1
export LD_LIBRARY_PATH="$NVIDIA_LIBS:$BASE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

jobs/wmt19/filter/model_v2.sh --devices cuda:0
```

`TF_USE_LEGACY_KERAS=1` 必须在 Python 进程启动前设置。只在导入 TensorFlow 后再设置
会让 Bicleaner 的 generator 继承 Keras 3 `PyDataset`，而 Transformers 的 legacy
TensorFlow model 使用 `tf_keras` data adapter，最终报无法处理输入。

跨服务器先检查版本和 GPU，再用小 split 走一次真实模型路径：

```bash
"$WORKSPACE_PYTHON" -c \
  'import bicleaner_ai, tensorflow as tf, transformers; print(tf.__version__, transformers.__version__, tf.config.list_physical_devices("GPU"))'

jobs/wmt19/filter/model_v2.sh \
  --split 'train[:16]' \
  --devices cuda:0 \
  --batch-size 16 \
  --no-metrics
```

如果输出的 GPU 列表为空，先检查 `LD_LIBRARY_PATH` 是否包含 shared base 下的
`nvidia/*/lib`；不要退回 host-local Python，也不要原地修改上述已发布 family。

## Installed Codec Environments

Fudan shared `/mnt` currently has these codec runtime families installed (2026-07-31):

| Family | Host smoke | Prefix | Runtime | Verified imports |
| --- | --- | --- | --- | --- |
| `cuda-12.1/py39-torch2.4-stable-sm80` | `121` A100 / `sm80` | `/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.1/py39-torch2.4-stable-sm80/conda` | Python 3.9, Torch `2.4.0+cu121` | `stable_codec`, `flash_attn`, `anytrain.codec.stable_codec.StableCodec` |
| `cuda-12.1/py39-torch2.4-stable-sm89` | `144` RTX 4090 / `sm89` | `/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.1/py39-torch2.4-stable-sm89/conda` | Python 3.9, Torch `2.4.0+cu121` | `stable_codec`, `flash_attn`, `anytrain.codec.stable_codec.StableCodec` |
| `cuda-12.4/py312-torch2.5.1-bicodec-sm80` | `121` A100 / `sm80` | `/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.4/py312-torch2.5.1-bicodec-sm80/conda` | Python 3.12, Torch `2.5.1+cu124` | `sparktts`, `transformers`, `flash_attn`, `anytrain.codec.bicodec.BiCodec` |
| `cuda-12.4/py312-torch2.5.1-bicodec-sm89` | `144` RTX 4090 / `sm89` | `/mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.4/py312-torch2.5.1-bicodec-sm89/conda` | Python 3.12, Torch `2.5.1+cu124` | `sparktts`, `transformers`, `flash_attn`, `anytrain.codec.bicodec.BiCodec` |

Shared wheel/cache locations:

- PyTorch cu121 / Python 3.9 wheels: `/mnt/pami202/zhuyin/dynamic/env/fudan/wheelhouse/cu121-py39`.
- PyTorch cu124 / Python 3.12 wheels, including `flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl`: `/mnt/pami202/zhuyin/dynamic/env/fudan/wheelhouse/cu124-py312`.
- Shared pip cache: `/mnt/pami202/zhuyin/dynamic/env/fudan/cache/pip`.

Activation should use exact prefix paths, for example:

    conda activate /mnt/pami202/zhuyin/dynamic/env/fudan/cuda-12.4/py312-torch2.5.1-bicodec-sm89/conda

## Do / Don't

Do:

- 用 capability family 选择环境：`cuda-12.4/py312-torch2.7-sm89`。
- 让 `jobs/env.sh` 集中设置共享 cache 和 location defaults。
- 通过环境变量覆盖主路径、cache 位置和 conda env。
- 在新增入口时验证默认参数能构造目标对象。

Don't:

- 用 hostname 作为公开环境目录：`pami201-env`、`server-a-torch`。
- 在 `src/` 或公开 loader 中写 `/mnt/pami201/...` 这类物理路径。
- 在普通 job wrapper 中复制 `HF_HOME`、`TORCH_HOME` 等 cache 派生逻辑。
- 在共享环境里静默降级或自动安装缺失依赖。
