# Fudan Remote Runbook

这份文档记录 workspace 在复旦共享机器上的内部运行约定。它可以写具体挂载、host
选择、GPU 观察和调参结论；这些内容不进入公开 loader，也不进入 third_party/anydataset
的通用文档。

## Documentation Boundary

Qwen-TTS / WMT19 speaker-grid 数据集的生产经验放在 workspace：

- workspace 负责 WMT19 数据根、Qwen-TTS speaker/role 展开、Opus store、复旦 /mnt
  路径、job wrapper 和本项目推荐默认值。
- anydataset 只负责通用 materializer、speaker grid、batch fallback、reader/writer
  参数语义等跨项目契约。
- 只有当结论不再依赖 Qwen、WMT19、复旦挂载或具体 GPU 时，才把它抽到
  third_party/anydataset 文档；不要在 anydataset 文档里写 /mnt/pami*、121/125/144
  或 workspace dataset 名。

## Remote Shell

远程 job 和排查默认走 bash：

~~~bash
ssh -o IPQoS=none -o BatchMode=yes -o ConnectTimeout=30 121 'bash -lc "..."'
~~~

不要用 zsh source jobs/env.sh；该入口按 bash 编写，并且会激活 conda、设置
PYTHONPATH、cache 和 Fudan dataset home。SSH 连接 121/125/144 时优先带
-o IPQoS=none，避免交互连接偶发卡住。

repo 代码同步使用 git，而不是 rsync。推荐流程是在本地 commit/push，然后在远端对应
checkout 里执行 `git pull --ff-only origin main`；如果远端 worktree 有未提交修改，先明确
stash 或人工处理，不要静默覆盖。rsync 只适合非 repo 的临时产物、日志或一次性数据检查。

## Storage

复旦的文件内容可以物理分布在不同共享盘，但开发和运行契约中逻辑上只有一个规范共享盘。
跨盘放置统一通过规范逻辑路径下的文件系统软链接实现；loader、script 和 job 只使用逻辑路径，
不得枚举多个 `/mnt/pami*` 根、按物理盘分支或增加多根 fallback。本文出现的具体挂载路径只记录
维护者可见的物理部署，不构成新的对外路径契约；`${STATIC_HOME}` / `${DYNAMIC_HOME}` 之外的
`/mnt/pami201`、`/mnt/pami14`、`/mnt/pami23` 是**历史根**，不在 location 定义里，只用于说明
既有软链接目标、历史 env 位置和清理记录，下游不得引用。

Fudan dataset publication status lives in `docs/fdu-assets.md`. Treat that file
as the asset registry before changing loader defaults, publishing selections, or
promoting staging stores into canonical roots.

Qwen-TTS 的规范逻辑入口是
`${STATIC_HOME}/datasets/wmt19/qwen_tts`。Fudan 当前将该入口软链接到容量更大的
`/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts` 实体；调用方只使用逻辑入口，不设置数据集专用
root 环境变量。

Qwen translation-speech 的规范逻辑布局是
`wmt19/machine_translation/qwen3-0.6b/[translation-lineage]/branches/<direction>/`
`text_to_speech/qwen/<speech-lineage>/{waveform,tokenizer/...}/<split>`。现有资产仍位于历史
`wmt19/qwen_tts/machine_translation/...` 实体目录；规范路径只在精确 view/split leaf 建 symlink
指向这些实体，dynamic materialization staging 使用同样的 leaf 映射。loader 和 job 只使用规范
路径，不把历史布局实现成代码 fallback。producer 使用旧 revision 期间不要移动实体目录或反转
symlink 方向。

Fudan filter cache 的位置拓扑由 `zhuyin.env.filter_cache_roots()` 导出：

~~~text
${STATIC_HOME}/anydataset/cache/filters  # canonical ANYDATASET_HOME root
/mnt/pami201/zhuyin/anydataset/cache/filters  # historical generations
~~~

第一项仍是 AnyDataset 的唯一规范写入根；第二项只供 workspace observer 和其他观察工具发现
历史 generation，不参与普通 filter 加载。具体观察工具不得重复维护这组 pami 路径。

WMT19 MOSS 动态视图按 `docs/datasets/wmt19.md` 发布到
`$STATIC_HOME/datasets/wmt19/moss_tts/{waveform,longcat}/<split>`；不要使用已删除 loader 的
`wmt19_tts/{base,longcat,...}` 目录。正式 Qwen-TTS audio store 的实体放在 pami201，但必须经由
上述 pami202 逻辑入口访问；不要让 loader、script 或 job 直接依赖实体路径。

## Host Scheduling Notes

144 是 8 张 RTX 4090 机器，优先承接单卡 CUDA 任务，尤其是可以按 `offset/limit` 拆 shard 的
数据生成、tokenizer view、特征抽取和单卡 smoke。这样可以把 121/125 等更适合多卡或 A100 显存需求的
机器留给 DDP/NCCL 任务。

2026-07-31 在 144 上验证到本机 NCCL 初始化异常：

- `<conda-root>/envs/py312`：Torch `2.9.0+cu129`、NCCL `2.27.5`，单进程单 GPU
  `init_process_group("nccl")` 直接 `SIGSEGV`。
- `<conda-root>/envs/py39`：Torch `2.8.0+cu128`、NCCL `2.27.3`，同样单进程单 GPU
  NCCL `SIGSEGV`。
- 2 进程 `gloo` all-reduce 正常，说明 `torchrun`、rendezvous 和普通多进程路径不是主因。
- `NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1` 未能修复，且单进程 NCCL 也崩，因此不像是纯多卡
  P2P/IB 路径问题；更像 144 当前 driver / CUDA runtime / NCCL 组合或驱动状态异常。

在 144 重启、重载 NVIDIA driver 或重新固定 runtime family 并重新通过 NCCL smoke 前，不要把
DDP/NCCL 正式任务放到 144。需要利用 144 多张卡时，优先提交多条互相独立的单卡 shard job，而不是
一个多卡 NCCL job。

## Shared Runtime Inventory

共享环境的命名、激活和维护契约见 [`dev-env.md`](dev-env.md)，依赖版本与安装入口见
[`../environments/default.yaml`](../environments/default.yaml) 与
[`../environments/_locations/fudan.yaml`](../environments/_locations/fudan.yaml)。本节只记录 Fudan 已安装
实例及真机验证，不作为版本来源。canonical family 直接发布在
`${DYNAMIC_HOME}/envs/`，名称使用 `py<version>-cu<version>[-用途]`，不再包含
`fudan`、框架版本或 GPU capability。

2026-08-06 已完成 canonical 迁移。Conda shebang、venv 配置、脚本和动态库中的历史 prefix
均已重定位，旧兼容入口、非便携环境和无 CUDA 维度的旧 cache 已删除。新 job 和文档只使用
`dynamic/envs/<family>`。

Profile-bound job 的部署索引固定在
`${DYNAMIC_HOME}/envs/by-profile/<profile-id>`。每项必须是直接指向精确
`.../conda` 或 `.../venv` prefix 的 symlink；`jobs/env.sh` 在 Conda 激活前读取该索引。
安装器和 verifier 完成、manifest 匹配且跨机器验证通过后才能发布或切换 symlink。缺失索引时
job 明确失败；不要把它临时指向下表中的历史 combined instance。只有 location 维护或替代共享
挂载才设置 `FUDAN_WORKSPACE_ENV_ROOT`，普通 wrapper 不设置该变量。

当前主环境：

| Family | Profile ID | Prefix | Verified hosts |
| --- | --- | --- | --- |
| `py39-cu121` | `stable_codec` (legacy) | removed on 2026-12-01 | legacy Python 3.9 closure; former hosts `121` A100、`122` RTX 2080 Ti、`144` RTX 4090 |
| `py312-cu124` | historical `bicodec` instance | removed on 2026-12-01 | superseded by the `torch_cuda129` prefix |
| `py312-cu128-cosyvoice-vllm` | retired | removed; no `by-profile/cosyvoice_vllm` index | CosyVoice source checkout was unavailable; environment removed on 2026-08-22 |
| `py312-cu130-vllm-omni` | `vllm_omni`; `moss_vllm_omni` remains probe | `/mnt/pami201/zhuyin/dynamic/envs/py312-cu130-vllm-omni/conda` | `121` A100 MOSS stage probe、`144` RTX 4090 Qwen3-TTS sweep |
| `py312-cu129-torch` | `bicodec`, `s2s_bicodec`, `longcat`, `qwen_translation`, `qwen_torch`, `speech_quality` | `/mnt/pami201/zhuyin/dynamic/envs/py312-cu129-torch/conda` | `144` RTX 4090、`145` RTX 4090 D |
| `py312-cu129-translation-quality` | `translation_quality` | `${DYNAMIC_HOME}/envs/py312-cu129-translation-quality/conda` | `145` RTX 4090 D real Bicleaner inference |
| `py312-cu129-dac` | `dac`, `dac_training` | `${DYNAMIC_HOME}/envs/py312-cu129-dac/conda` | `144`/`145` activation、`145` RTX 4090 D producer/training-consumer smoke |
| `py312-cu129` | `qwen_torch`, `longcat`, `speech_quality` historical combined instance | removed on 2026-12-01 | superseded by the `torch_cuda129` schema 2 prefix |
| `py312-cu129-qwen-torch` | `qwen_torch` | removed on 2026-12-01 | superseded by the `torch_cuda129` schema 2 prefix |
| `py312-cu129-moss-tts` | `moss_torch` | `${DYNAMIC_HOME}/envs/py312-cu129-moss-tts/conda` | `121` A100、`144` RTX 4090; schema 2 verifier and `jobs/env.sh` activation passed |
| `py312-cu129-qwen35` | `s2s_qwen35` | `${DYNAMIC_HOME}/envs/py312-cu129-qwen35/conda` | `121` A100、`144` RTX 4090、`145` RTX 4090 D; schema 2 verifier and `jobs/env.sh` activation passed; `121` A100 Qwen3.5 padding-free forward and gradient check |

上表只列仍在盘上的实例。合并前的 per-profile prefix（`py312-cu124-bicodec`、
`py312-cu129-longcat`、`py312-cu129-s2s-bicodec`、`py312-cu129-speech-quality`、pami201 上
旧的 `py312-cu129-translation-quality`）、CosyVoice 退役线的 `py310-cu128-cosyvoice-vllm` 和
`py312-cu129-cosyvoice-vllm-trt`、历史实例以及两个隔离入口 `py39-cu121-stable-train`、
`py312-cu124-bicodec-glm4-debug` 均已于 2026-12-01 删除。`torch_cuda129` 只保留
`/mnt/pami201` 上被索引的那一份；pami202 上的第二份同名 prefix 已删除，wrapper 和维护
脚本通过 `${DYNAMIC_HOME}/envs/by-profile/<id>` 选择 runtime，不要再写 family 路径。

2026-08-17 已完成 runtime/profile 两层部署。`bicodec`、`s2s_bicodec`、`longcat`、
`qwen_translation`、`qwen_torch` 和 `speech_quality` 的 `by-profile` 索引已原子切到同一个
`torch_cuda129` schema 2 prefix；`translation_quality` 已切到独立
`translation_quality_cuda129` prefix；`dac` 和 `dac_training` 已切到独立
`dac_cuda129` prefix。三组索引均在 144 和 145 通过真实 `jobs/env.sh` 激活校验。

2026-08-22 已将 MOSS-TTS 迁移到干净的 `moss_torch_cuda129` schema 2 prefix，固定
Python 3.12.13、Torch/TorchAudio 2.9.1+cu129、TorchCodec 0.8.1、Transformers 5.0.0
和 ffmpeg 6.1.1；`by-profile/moss_torch` 已在 121 和 144 通过 verifier 与真实
`jobs/env.sh` 激活校验。旧的冲突 prefix 已删除。

2026-11-29 已为 speech-to-speech 的 Qwen3.5 主干部署独立的 `qwen35_cuda129` schema 2
prefix，固定 Python 3.12.16、Torch/TorchAudio 2.9.1+cu129、TorchCodec 0.8.1、
Transformers 5.23.0、Liger Kernel 0.8.5、FlashAttention 2.8.3、Flash-Linear-Attention 0.6.0
和 causal-conv1d 1.7.0；`by-profile/s2s_qwen35` 已在 121、144、145 通过 verifier 与真实
`jobs/env.sh` 激活校验，安装日志在
`${DYNAMIC_HOME}/logs/workspace/environments/s2s_qwen35-install.log`。安装时设置
`WORKSPACE_CONDA_EXE=/home/zhuyin/anaconda3/bin/conda`、
`WORKSPACE_PROFILE_CONSUMER=${DYNAMIC_HOME}/repos/speech-to-speech` 和
`PIP_FIND_LINKS=${DYNAMIC_HOME}/envs/py312-cu129-qwen35/wheels`。Fudan 访问不到 GitHub
Releases：causal-conv1d 在 144 上用 conda `cuda-nvcc==12.9.86` 从源码编译
（`CAUSAL_CONV1D_FORCE_BUILD=TRUE`，ninja 并行约 9 分钟），FlashAttention 用预先取回的
`flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl`（sha256
`4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810`）。这次部署先手动装通
编译部分，再在同一个 prefix 上重跑官方 installer 生成 manifest，所以 installer 的编译步骤
本身还没有在全新 prefix 上从头走过一遍。121 A100 上的
padding-free 验证：官方 Transformers 5.23.0 加真实 fla / causal-conv1d kernel，打补丁后的
packed 批次与逐样本前向 logits 零偏差（未打补丁的对照组有跨样本泄漏，最大 0.032），
sum reduction 下 loss 一致、全部参数梯度最大相对偏差 0.72%。对应的回归测试是
speech-to-speech 的
`tests/test_qwen35_varlen.py::test_stock_build_packed_matches_per_sample_on_gpu`。

2026-12-01 做了一次占用清理（`pami201` 挂载当时已用 99%）。除上面列出的环境外，还删除了：
共享 pip 缓存；`/mnt/pami201/zhuyin/dataset/dns4`（572 GB，所有仓库零引用，最后读取
9 月 9 日）；pami201 上 7–8 月的 WMT19 TTS 切片、`anydataset/wmt19-model-v2-*` 和
`huggingface/cosyvoice`；pami201 上没有路径引用的 `models/Qwen3-Omni-30B-A3B-Instruct` 副本
（`qwen3-omni` 走 HF 缓存路径）；anycodec `train/semantic` 下 10 月 25 日后未再读取的运行
（pami202 的 024、025、051、053、054、113、116，pami201 的 117–120），仍在使用的运行
（112、052、121）和 `train/speech-to-speech` 下的 021 pilot 只保留每个 `checkpoints/` 里的
`last.ckpt` 与 `best*.ckpt`；`${DYNAMIC_HOME}/debug` 下 11 月 1 日后既无修改也无读取的
289 个条目。三台节点的本地盘清掉了 pip/conda 缓存、Anaconda 安装包、6–7 月的
`~/anycodec_runs` 和 `~/local-runs` 训练输出、6 月的本地 checkout 依赖副本、本地 conda
旧环境和过期的模型/数据缓存。历史 wrapper 里直接写这些 prefix 或数据路径的条目需要改用
`by-profile/<id>` 或重新生成数据后才能再跑。

共享 prefix 使用 Python 3.12.13、Torch/TorchAudio 2.9.1+cu129、TorchCodec 0.8.1、
Transformers 4.57.3、NumPy 2.5.2、FlashAttention 2.8.3、Qwen-TTS 0.1.1、
LongCat 0.1.0 和 Spark-TTS 0.1.0。144/145 均通过真实 FlashAttention2 bf16 kernel；144
完成 Qwen-TTS、BiCodec、LongCat 和 Whisper/UTMOS CUDA smoke，145 也完成共享 prefix
import/kernel 检查。VCTK speech-quality smoke 的 UTMOS 为 3.895851，Whisper WER 为 0，
峰值 reserved memory 9.156 GiB。

DAC 不能并入共享 prefix：最新 `descript-audiotools==0.7.2` 要求 `protobuf<3.20`，而
Qwen-TTS 的 ONNX Runtime 要求 `protobuf>=4.25.8`。独立 `dac_cuda129` prefix 固定
Protobuf 3.19.6，并通过 manifest、`pip check` 和 145 encode/decode。AnyTrain `96ed604`
使通用 frame-rate helper 接受上游 `np.int64(512)` hop length；Workspace 公共 provider
产出 `[87, 9]` 码流，audio-representation-generator 训练消费者产出
`[1, 87, 1024]` 特征。`dac` 和 `dac_training` 的 `by-profile` 索引已原子发布。

The `qwen_torch` prefix is now a schema 2 manifest through
`by-profile/qwen_torch`, which points directly to the prefix above. Its verified
closure contains Python 3.12.13, Torch 2.9.1+cu129, CUDA NVCC 12.9.86,
Transformers 4.57.3, Accelerate 1.12.0, Qwen-TTS 0.1.1 at the registry revision,
and FlashAttention 2.8.3. The matching official cp312/Torch 2.9/CUDA 12 wheel is
retained under the family `wheels/` directory with SHA256
`4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810`;
its filename is normalized to the wheel metadata version so current pip accepts
it through `PIP_FIND_LINKS`. Installation and verifier output is appended to
`${DYNAMIC_HOME}/logs/workspace/environments/qwen_torch-install.log`.

The canonical Qwen checkpoint artifact is
`${STATIC_HOME}/models/qwen3-tts-customvoice/0c0e3051f131929182e2c023b9537f8b1c68adfe`.
It was published atomically from the existing Hub cache through Workspace's
artifact API and carries the matching ready manifest. On `144`, a real
FlashAttention2 bf16 kernel passed before the `cycle_v2` translation-speech
producer committed an 8-row smoke and then a 64-row production fragment. Batch
8 used about 11.9 GB in the Qwen process and remained live while a colocated
WHAM workload brought board memory as high as 23.35 GB. This is evidence for a
shared-card starting point, not permission to increase batch size without a new
headroom measurement.

The default selected-input Qwen lineage is `cycle_v3`, backed by the shared
`vllm_omni` profile and its published `by-profile/vllm_omni` index. Its production
start point is concurrency 4, pair batch 4, and `gpu_memory_utilization=0.45`;
it deliberately leaves `max_new_tokens` unset. On `144 / GPU1`, the real
production-path probe committed two 4-pair fragments, decoded all 16 Opus files,
and resumed from row 4 to row 8. The provider stages took 7.77 and 6.60 seconds;
the full first process paid a 233-second cold engine warmup, while the cached
stage-0 engine initialized in 20.49 seconds. The PyTorch `cycle_v2` lineage
remains bound to `qwen_torch` and its existing store as an explicit rollback.
Job wrappers resolve the lineage-to-profile mapping before
`jobs/env.sh`, so switching engines never activates one environment and then
tries to repair it in process.

The canonical `cycle_v3` runner started on `144 / GPU1` with pair batch 4 and
64-pair fragments. It published 72 durable rows, sustained about 0.7 pair/s,
and sampled 22,304 MiB board memory during generation. The former `cycle_v2`
runner stopped with 584 durable rows and released GPU5 and its producer lock.
The detached vLLM log is
`$DYNAMIC_HOME/logs/anydataset/wmt19-machine-translation-qwen3-0.6b-train/qwen-tts/zh-en-cycle-v3.log`.

A matched 64-pair replica probe on physical GPU0/GPU2 measured `1.1866 pair/s`
of hot provider capacity versus `0.6221 pair/s` on one GPU (`1.9075x`, 95.4%
scaling efficiency). Each worker remained an independent `world_size=1`,
`tensor_parallel_size=1` model and peaked at 21,100/20,960 MiB. Including model
load, spawn, shutdown, and commit, the short-run wall throughput improved only
`1.3418x`; use replicas for long-lived producers rather than short bounded
processes. The complete measurement and evidence paths are in
[`018-wmt19-qwen-vllm-replica-scaling.md`](experiments/results/018-wmt19-qwen-vllm-replica-scaling.md).

The first canonical PID later exited at 264 rows on an upstream NFS stale file
handle, not a vLLM or OOM failure. PID `3750122` resumed the same store on GPU1
and advanced past 456 durable rows. The job remains fail-fast; a detached
process does not provide automatic crash restart.

### Filtered Live Reader

The translation-speech input filter is an index projection over the same map-style
dataset contract; it does not have a separate WMT19 reader. Fixed `load()` and
growing `open_live()` differ only in whether the committed metadata prefix can
advance. Both must preserve `__getitems__` batching through selection remapping,
DataLoader adaptation, and the direct `num_workers=0` materializer path.

On 2026-08-15, the filtered Qwen producers exposed a generic batching regression:
the accepted selections already contained millions of rows, but reader batches
took about 9-10.7 seconds for four pairs and left vLLM waiting. AnyDataset
`aea974d`, `2b84c1f`, `a77b595`, and `8c15fa0` respectively reuse the live
selection prefix, avoid positive batch length refreshes, preserve batched map
reads through the runtime adapter, and batch the single-device direct path.
After rollout, both directions read subsequent four-pair batches in 0.05-0.06
seconds while the provider remained about 0.7 pair/s. The producer is therefore
provider-bound; increasing reader workers is not the current throughput lever.
The matched progression and validation are recorded in
[`019-wmt19-live-selection-reader-performance.md`](experiments/results/019-wmt19-live-selection-reader-performance.md).

The CUDA 13 wheels report distribution versions `torch==2.11.0` and
`torchaudio==2.11.0`; `torch.__version__` includes the runtime suffix
`2.11.0+cu130`. The environment registry checks the distribution versions and
checks CUDA `13.0` separately.

WMT19 动态链的 MOSS backend 使用该隔离 Transformers 5.0.0 runtime。
环境变更前后的 `pip freeze`、安装日志和导入验证记录保存在 family 的
`maintenance/2026-08-06-transformers-5.0.0/`。

旧 Stable `sm80`/`sm89` 基础环境的包清单和 flash-attn binary 完全一致，新 `py39-cu121`
统一指向其中一份。旧 BiCodec 环境发生过真实依赖漂移；新 `py312-cu124` 选择包含较新训练依赖和
Transformers 4.51.3 的版本，并已在 A100、RTX 4090 上交叉验证；Transformers 4.46.2 的旧环境
已删除。

### WMT19 Translation Filter

WMT19 generated-translation `model_v2` decision 使用 `translation_quality` capability。
当前 Fudan 部署是独立的 schema 2 `translation_quality_cuda129` prefix；Bicleaner 3.6
要求 NumPy `<2` 和 TensorFlow `<2.21`，不能与要求 NumPy `>=2.2.3` 的 Spark-TTS 合并。
验证闭包固定 NumPy 1.26.4、TensorFlow 2.20.0、TF-Keras 2.20.1、Torch/TorchAudio
2.9.1+cu129 和 Transformers 4.57.3。`by-profile/translation_quality` 已自动选择该 prefix；
下面的显式导出只用于维护：

```bash
export WORKSPACE_PROFILE_ID=translation_quality
export WORKSPACE_SKIP_CONDA_ACTIVATE=1
export WORKSPACE_PYTHON=/mnt/<shared-root>/envs/py312-cu129-translation-quality/conda/bin/python
export WORKSPACE_ENV_HOME=/mnt/<shared-root>/envs/py312-cu129-translation-quality
export TF_USE_LEGACY_KERAS=1
```

The historical `py312-cu129` overlay carried Python 3.12.12, TensorFlow 2.20.0,
Bicleaner AI 3.6, `tf_keras 2.20.1`, Transformers 4.57.3 and the Bicleaner
checkpoint cache. On 2026-08-06 it completed real Bicleaner GPU inference on
`125` RTX 3090 and exposed Torch and TensorFlow GPUs on `144`. That observation
does not make the historical combined overlay the verified
`translation_quality_cuda129` runtime. The schema 2 prefix completed real
Bicleaner inference on `145`: the pinned model returned score `0.681004` for a
small bilingual pair, TensorFlow peak memory was 2.474 GiB, and both TensorFlow
and Torch exposed the RTX 4090 D.

For a newly installed `translation_quality` prefix, export `LOCATION=fudan`,
`WORKSPACE_PROFILE_ID=translation_quality`, `WORKSPACE_SKIP_CONDA_ACTIVATE=1`,
`WORKSPACE_PYTHON`, `WORKSPACE_ENV_HOME`, and `TF_USE_LEGACY_KERAS=1` before
launching the wrapper. If the verified prefix relies on a separately published
CUDA runtime overlay, its documented `LD_LIBRARY_PATH` must be set before Python
starts; do not point `WORKSPACE_PYTHON` at an unmanifested historical prefix.

`TF_USE_LEGACY_KERAS=1` 必须在 Python 启动前设置，否则 Bicleaner generator 会走 Keras 3
`PyDataset`，与 Transformers legacy TensorFlow model 使用的 `tf_keras` data adapter 冲突。

跨服务器先检查版本和 GPU，再用小 split 走一次真实模型路径：

```bash
"$WORKSPACE_PYTHON" -c \
  'import bicleaner_ai, tensorflow as tf, transformers; print(tf.__version__, transformers.__version__, tf.config.list_physical_devices("GPU"))'

jobs/wmt19/translation/filter/model_v2.sh produce \
  --branch zh-en \
  --device cuda:0 \
  --batch-size 16 \
  --once \
  --split 'train[:16]'
```

如果 GPU 列表为空，先检查 `LD_LIBRARY_PATH` 是否包含 shared base 下的 `nvidia/*/lib`；不要退回
host-local Python，也不要原地修改已验证的核心 runtime 组合。

共享包缓存：

- PyTorch cu121 / Python 3.9 wheels：`${DYNAMIC_HOME}/envs/wheelhouse/cu121-py39`。
- PyTorch cu124 / Python 3.12 wheels：`${DYNAMIC_HOME}/envs/wheelhouse/cu124-py312`。
- pip cache：`${DYNAMIC_HOME}/envs/cache/pip`。

激活时使用完整 prefix，例如：

```bash
conda activate /mnt/<shared-root>/envs/py312-cu129-translation-quality/conda
```

## WMT19 CosyVoice vLLM Performance

WMT19 source-owned speech 和 translation-speech 的 CosyVoice2/3 路径使用隔离的
`py312-cu128-cosyvoice-vllm`。2026-08-11 在 `145 / GPU6` 的 RTX 4090 D
（24,564 MiB）上，两版的生产起点都是：

~~~text
load_vllm=true
max_concurrency=4
batch_size=4  # omitted batch_size follows max_concurrency
~~~

每个点处理固定 8 pair，分 source/target 两阶段生成 16 个 waveform。两次运行的均值中，
CosyVoice2 并发 2/4 分别为 0.6622/0.6988 pair/s，CosyVoice3 为
0.8024/0.9002 pair/s。并发 4 的最大板卡显存分别为 8,787 和 10,515 MiB；并发 8
在两版都回退，不要因为显存充足继续调高。上游没有端到端 list batch API：vLLM 只对并发
标量请求的 LLM 阶段做 dynamic batching，Flow/HiFT 仍逐条解码。

双卡 data-parallel follow-up 使用 GPU6/7 各一个独立 provider 进程、每卡
`max_concurrency=4`。两组 matched 对照得到 1.705x 和 1.854x 加速，均值 1.783x，
双卡扩展效率约 89.1%；固定 seed 复测达到 1.8315 pair/s，每卡峰值 10,587 MiB。

同一 canonical store 的双卡 materializer 已由 AnyDataset `5989c2f` 和 AnyTrain
`888c74a` 完成真机验证。父进程只暴露提交到的物理卡，例如
`CUDA_VISIBLE_DEVICES=6,7`；生产 CLI 保持默认 `device=auto`，或 Python API 显式传
`device=("cuda:0", "cuda:1")`。AnyDataset 在每次 `spawn` 前把对应物理 token 单独交给
worker，worker 内统一用 `cuda:0` 加载完整 provider 及其 vLLM engine-core。不要把物理编号
`cuda:6/cuda:7` 再传进已经收窄的进程。local CUDA 多 worker 只支持默认
`process_start_method="spawn"`；`fork` / `forkserver` 会直接报错。

128 pair / 256 waveform 的 matched 对照中，单卡与双卡 AnyDataset wall 分别为
290.33/193.34 秒，端到端加速 1.502x。去掉冷加载、写盘和 commit 后，双卡热 provider
能力为 1.3098 pair/s，是单卡 0.6836 pair/s 的 1.916x，扩展效率 95.8%；audio realtime
从 13.447x 提升到 26.074x。双卡峰值为 11,757/11,711 MiB，重叠驻留期平均 SM 为
52.0%/50.8%，任务退出后都回到 18 MiB。短任务仍会被约 49--52 秒冷加载和 fragment
提交成本主导；双卡用于长前缀容量，极短 probe 默认单卡。

真实 Workspace -> AnyDataset -> AnyTrain paired provider smoke 也已在 `145 / GPU7`
通过：2 pair/4 个 24 kHz waveform，加载 54.38 秒，加载后合成 3.69 秒。vLLM 使用
`spawn`，临时 smoke 必须从带 `if __name__ == "__main__"` 的真实 Python 文件启动，不能从
stdin 启动。ONNX Runtime GPU 需要把该环境 `site-packages/nvidia/*/lib` 和环境 `lib`
加入 `LD_LIBRARY_PATH`。

WeText 的 ModelScope lookup 在无 token 环境返回 403，上游会记录 text frontend 不可用并退回
基础 normalization；当前吞吐只代表该 fallback。完整 sweep、修复边界、revision 和证据见
[`014-wmt19-cosyvoice-vllm-concurrency.md`](experiments/results/014-wmt19-cosyvoice-vllm-concurrency.md)。

### TensorRT Acoustic Decoder

2026-08-13 在 `145 / GPU6,7` 的 matched fp16 对照中，CosyVoice3 的 vLLM +
TensorRT 并发 4 达到 2.1948 sample/s、10.392x audio realtime 和 14,569 MiB
峰值板卡显存；vLLM + Torch 为 1.0923 sample/s、4.997x 和 9,445 MiB。
TensorRT request throughput 加速为 2.009x，生产长任务应启用
`acoustic_engine=tensorrt`。

首次运行会把 1.3 GB ONNX estimator 编译成约 667 MB plan，本次耗时 85.9 秒；不要让多个
worker 并发构建同一 plan，生产启动前先串行生成并复用。包含首次 plan 构建的 load time 为
218.0 秒，Torch 对照为 110.7 秒；短任务若没有已有 plan，TensorRT 的 cold-start 成本可能
超过 steady gain。两点的 ONNX Runtime 都因 `libcudnn_adv.so.9` 未加入 `LD_LIBRARY_PATH`
回退 CPU，后续 CUDA-ONNX 重测必须同时更新两边，不能只优化其中一个点。

## AnyTrain TTS vLLM-Omni Performance

Qwen3-TTS 和 MOSS-TTS 共用 `py312-cu130-vllm-omni` family。直接调用完整 Python
路径仍不够：vLLM-Omni stage 子进程需要该 prefix 下的 `ninja`，提交时必须把
`$FAMILY/bin` 放在 `PATH` 前部。`first_completed_request.seconds` 是离线完整 waveform
延迟，不是流式 TTFA。

### Qwen3-TTS CustomVoice

2026-08-13 在 `144` 的独立 RTX 4090 上，vLLM-Omni 0.26 使用
`gpu_memory_utilization=0.45` 和 256 max tokens 的 sweep 为：

| Concurrency | Sample/s | Audio realtime | Peak MiB |
| ---: | ---: | ---: | ---: |
| 1 | 2.0779 | 6.483x | 17,259 |
| 2 | 2.4882 | 10.649x | 17,259 |
| 4 | 4.2493 | 18.399x | 17,953 |
| 8 | 4.6875 | 24.797x | 19,245 |

生产起点固定并发 4；并发 8 只增加 10.3% request throughput，却多用 1,292 MiB。
PyTorch batch-4 对照仅为 0.3332 sample/s 和 1.433x realtime，因此 vLLM-Omni c4
在当前两套 pinned production runtime 下观察到 12.75x request throughput。两边各测 8 个
请求并生成近似的 34.40/34.64 秒音频，因此不是短输出造成的假加速；但 PyTorch 与 Omni
分别使用 Torch 2.9/CUDA 12.9 和 Torch 2.11/CUDA 13.0、不同物理 RTX 4090，且只有两个
steady batch，采样默认值、生成 token 数和音质尚未完全对齐。该数字用于当前部署容量规划，
不能全部归因于 vLLM-Omni 引擎本身；严格引擎结论需要同卡同 runtime 的质量 gate 重测。
不要使用常见的 `gpu_memory_utilization=0.85`：Code2Wav stage 初始化会 OOM，失败点峰值为
24,047 MiB。

### MOSS-TTS v1.5

vLLM-Omni 0.26 的默认 `moss_tts.yaml` 在 24 GB RTX 4090 和 40 GB A100 都不能启动
完整两阶段 pipeline。A100 上 stage 0 权重为 16.33 GiB，并按 0.85 utilization 分配
16.53 GiB KV cache，板卡达到 34,517 MiB；stage 1 codec 已占约 5.77 GiB 后再申请
20 MiB 时只剩 5.38 MiB，明确 OOM。24 GB 卡更早在 stage-1 初始化失败，不作为候选设备。

40 GB A100 必须使用 low-memory deploy 配置：stage 0/1 utilization 为 0.60/0.12，
stage 1 强制 eager 并禁用 FlashInfer autotune。stage 0 仍保留 48,608 KV tokens，足以容纳
11.87 个满 4,096-token 请求。完整边界和失败证据见
[`015-anytrain-tts-engine-performance.md`](experiments/results/015-anytrain-tts-engine-performance.md)。
low-memory 配置已经解决 A100 40GB 上的初始化 OOM（峰值约 33,674 MiB），但上游
MOSS Audio Tokenizer 权重映射只加载 `1600/1606` 个张量，缺少 6 个参数；因此尚无
有效音频吞吐结果，也不要把 MOSS vLLM-Omni 标记为 production-ready。修复映射后再跑
c1 音频 smoke，确认成功后才继续 c2/c4 sweep。

MOSS 大 checkpoint 不要直接从拥塞的 `/mnt/pami*` 冷加载。一次共享盘尝试使 stage 0
超过 vLLM-Omni 默认 600 秒 orchestrator timeout；复制到 host-local/tmpfs 后四个 shard
只需 5.65 秒。共享盘恢复后仍应为大模型启动显式设置更高的 `init_timeout` 和
`stage_init_timeout`，避免 I/O 抖动被误判为模型或显存失败。

## WMT19 MOSS Translation-Speech Performance

WMT19 translation-speech 的 MOSS source-reference 路径使用隔离的
`py312-cu129-moss-tts` 环境。2026-08-10 在 `121 / GPU1` 的干净
A100-PCIE-40GB 上，当前生产起点是：

~~~text
batch_size=4
num_workers=0
write_workers=1
reference_seconds=3.0
dtype=auto
attn_implementation=sdpa
~~~

冷启动 batch-1 基线中，8 个 zh-en pair 生成 140.24 秒有效音频，无 OOM。总耗时 357.24
秒，其中模型和 codec 加载 241.99 秒；加载后的 provider 吞吐是 0.07042 pair/s、
1.234x realtime 和 14.81 个 12 Hz codec-equivalent token/s。峰值板卡显存 24,561
MiB，几乎等于 RTX 4090 D 的 24,564 MiB 总容量，与 24 GiB 卡上的 batch-1 OOM 一致。
按 10%-20% buffer，MOSS 至少需要 30 GiB 档位，正式运行优先使用 40 GiB A100；不要把
24 GiB 卡作为可用配置。

pair-aware batch adapter 打开后，同一张 40GB A100、单个已加载 provider 的后续 sweep 为：
batch-1 0.0860 pair/s、batch-2 0.1314 pair/s、batch-4 0.2039 pair/s；batch-4 峰值板卡
显存 24,831 MiB，realtime 3.462x，12 Hz codec-equivalent token/s 为 41.54。当前单卡容量
规划按约 0.20 pair/s 作为已验证上限；这不是理论极限，除非补 batch-8 和更长 prefix 的
OOM/质量验证，否则不要假设更高吞吐。batch_size=1 只作为 smoke 或最保守 fallback。

短任务主要被 242 秒加载时间支配，正式物化应保持 provider 长驻并连续处理较长 prefix。
reader/writer 分别达到 34.94/26.41 pair/s，不是瓶颈。当前有效性能杠杆已经是 provider
batch size，而不是增加 `num_workers` 或 `write_workers`。Transformers 通用
`device_map="balanced"` 会拆散 extension embeddings，不能作为多卡 fallback。

完整对照、失败边界和证据见
[`012-wmt19-translation-speech-performance.md`](experiments/results/012-wmt19-translation-speech-performance.md)。

## WMT19 Translation-Speech Filter Performance

Whisper large-v3 + UTMOS22 的 speech-quality filter 在 `145 / GPU6` RTX 4090 D
上的生产默认是：

~~~text
batch_size=16
num_workers=1
write_workers=1
commit_samples=64
device=cuda:0
~~~

Growing Qwen `cycle_v3` waveform branches use the long-lived follower with these
execution defaults:

```bash
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 \
  --device cuda:0 --batch-size 16 --num-workers 1 --write-workers 1
```

`audit --samples N` remains the bounded prefix command used by already-running
task cards and one-off acceptance checks. `follow` and `audit` publish the same
decision identity, so switching execution policy does not create another filter
generation.

2026-08-11 使用最新 Workspace `fbbff80`、AnyDataset `8782e1e` 和 AnyTrain
`5e5b61d` 的 batching 路径，对同一 32 pair / 726.0 秒有效音频做 matched sweep：
batch-8 为 1.814 pair/s、41.15 音频秒/s，batch-16 为 2.450 pair/s、55.59
音频秒/s，提升 35.1%。batch-16 Torch reserved 峰值 16.26 GB；batch-32
在 24 GB 卡上 OOM，因此不要作为生产默认。

`num_workers=1` 只负责 DataLoader 预取，不会复制 Whisper/UTMOS predicate。
单独读取达到约 21 pair/s，比 batch-16 evaluator 快约 7.6 倍；继续增加 reader
worker 不会成为主要性能杠杆。batch-8/16 telemetry 的活跃区间平均 SM 55.7%、
memory utilization 32.4%、功耗 176 W，峰值板卡显存 15,963 MiB。该路径不使用
FlashAttention2。

AnyTrain `0517640` 已发布 `torch.cat` batch-shape 修复，使 UTMOS backend
收到 `[B,T]`；生产 audit 必须使用该 revision 或更新版本。完整性能证据见
[`013-wmt19-translation-speech-filter-performance.md`](experiments/results/013-wmt19-translation-speech-filter-performance.md)。

## WMT19 Native Qwen Validation Speech

原生 validation speech 不经过 `translations()`：`WMT19(split="validation")` 在当前 pinned
revision 上实读为 3,981 条 pair，Vivian/Ryan 按 pair index cycle，两个 role 使用同一 speaker。
生产入口固定到当前 Qwen3-TTS vLLM-Omni backend：

~~~bash
CUDA_VISIBLE_DEVICES=6 \
jobs/wmt19/qwen_tts/source_validation_speech.sh --device cuda:0
~~~

输出是 `$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation`。该 backend 按现有
cycle-v3 production 证据需要一张具有完整 24 GB headroom 的卡；不要把它投到只剩约 20 GB 的
4090，也不要与 121 上已有 24--30 GB resident process 叠加。按约 0.6 pair/s 估算，3,981 pair
约需 1.8--2 小时，首次运行先用 `--max-new-samples 4` 验证真实 resume、显存和 fixed read，再续跑
全量。

## Qwen-TTS WMT19 Speaker-Grid Job

生产入口：

~~~bash
LOCATION=fudan \
CUDA_VISIBLE_DEVICES=3 \
jobs/wmt19/qwen_tts/speaker_grid/waveform.sh \
  --device cuda:0 \
  --batch-size 32 \
  --num-workers 4 \
  --write-workers 2 \
  --write-prefetch 4 \
  --fragment-samples 64
~~~

新生产不传显式 root；wrapper 按 source filter、role、speaker、provider 和 output contract 选择
`train_0_10000_v2_<digest>`。batch、worker 和 host 等执行参数不进入目录 identity。需要消费精确
waveform root 时，直接向 tokenizer wrapper 传 `--input-root`；精确输出传 `--output-root`。

默认规模是 10,000 条 WMT19 source sample。source/target × vivian/ryan 后会生成
40,000 条 flat audio。正式输出使用 Ogg/Opus file view，默认压缩级别 0.8；如只追求写入速度，
Opus 压缩级别 0.3 略快，但存储体积会稍大。

121 的 A100-PCIE-40GB 上当前推荐高吞吐配置是：

~~~text
batch_size=32
num_workers=4
prefetch_factor=2
write_workers=2
write_prefetch=4
commit_samples=64
attn_implementation=flash_attention_2
dtype=bfloat16
audio_format=opus
~~~

这个配置在单张 A100 40GB 上接近显存上限，观察到约 38.7/40GB。不要把 40GB A100 的
默认 batch 继续盲目推到 48/64；如果要试，先在非正式 GPU 上用至少 64 条样本的小 sweep
验证 OOM fallback 和实际吞吐。

## Tuning Notes

调 batch size 时，测试 limit 必须至少覆盖几个完整 batch；limit=8 不能说明 bs16 或
bs32 的真实吞吐。

121 上已跑过的有效 sweep：

| Test | Time | Conclusion |
| --- | ---: | --- |
| limit=32, bs8, nw4 | 218.6s | batch 未充分利用 GPU |
| limit=32, bs16, nw4 | 134.3s | 明显快于 bs8 |
| limit=32, bs16, nw24 | 134.0s | num_workers=24 相比 4 无有效提升 |
| limit=64, bs16, nw4 | 221.4s | 稳定但不够快 |
| limit=64, bs24, nw4 | 196.0s | 有提升 |
| limit=64, bs32, nw4 | 144.6s | 当前最佳 |

解释：

- num_workers 不是主瓶颈；reader 通常已经领先 provider，nw24 与 nw4 差异很小。
- write_workers=2 比 write_workers=4 更稳更快，避免 Opus 写入和 NAS flush 过度竞争。
- 低 GPU 利用率主要来自 Qwen-TTS autoregressive generate/provider，本质上不是 reader
  worker 不够；batch size 是最有效的第一杠杆，但 bs16 到 bs32 不应预期线性翻倍。
- anydataset 的 batch OOM fallback 只能处理模型已加载后的生成 batch OOM；如果 GPU 在
  model load 阶段已经被其他进程占满，fallback 不会救，需要先换干净 GPU。

## GPU Utilization Diagnosis

2026-07-31 在 121 / A100-PCIE-40GB / GPU3 上观察到的正式 run：

~~~text
batch_size=32
num_workers=4
write_workers=2
commit_samples=64
dtype=bfloat16
attn_implementation=flash_attention_2
audio_format=opus
~~~

现象：

- GPU memory 约 37/40GB，说明模型和 batch 已经实际放在 GPU 上，batch 也接近单卡显存上限。
- SM utilization 约 38-40%，power draw 约 45-65W/250W；不是典型的满算力状态。
- 主 Python 进程约 117% CPU，其中一个主线程约 99.6% CPU；其它线程大多在 futex 等待。
- reader worker 基本空闲，reader 速度可到 900-1100 sample/s；provider 约 0.5-0.6 sample/s，
  writer 约 0.6 sample/s，pending 通常只有 1。
- /proc IO 读写量相对运行时间很低；没有看到 disk/NAS 成为主瓶颈。

结论：

- 这不是代理、网络、reader、num_workers 或 Opus 写入导致的低利用率。
- workspace 和 anydataset 没有把 batch 拆成单条；`QwenTTSProvider.call_batch()` 会把
  text/speaker list 传给 anytrain 的 `QwenCustomVoiceTTS.synthesize_custom_voice()`，再进入
  Qwen3-TTS 的 `generate_custom_voice()`。
- 当前瓶颈更像 Qwen3-TTS / HuggingFace `generate` 的 autoregressive token loop、sampling、
  hidden_states 收集和同步开销。Qwen3-TTS core 里最终调用 `self.talker.generate(...)`，然后从
  `talker_result.hidden_states` stack 出 codec codes；这一层天然容易出现 GPU 显存高、SM 不满、
  单 Python 主线程忙的形态。
- `num_workers` 从 4 拉到 24 不会显著改善这个形态；`write_workers` 继续增大也不是主杠杆。

后续如果还要提速，优先级如下：

1. 按 `offset/limit` 切 shard，在 144 或其它可用 GPU 上跑多条独立单卡 job；这是当前最有效的
   生产提速方式，也避开 144 当前的 NCCL 风险。
2. 单卡继续调参时，只围绕 `batch_size`、`max_new_tokens`、sampling 参数和输出质量做小 sweep；
   不要把时间花在大幅增加 `num_workers`。
3. 如果要优化 Qwen3-TTS 单卡实现，先给 wrapper 加分段计时，拆出 tokenize、`talker.generate`、
   speech tokenizer decode、Opus encode；再评估是否能减少 hidden_states 收集或改成更直接的
   codec id 返回路径。

## Resume And Fingerprint Notes

2026-07-31 的历史 run 使用以下旧 hidden resume 路径；它只用于按原 identity 恢复，
不得作为新 v2 发布路径：

~~~text
${STATIC_HOME}/datasets/wmt19/qwen_tts/speaker_grid/waveform/.train_0_10000_fa2_bs32_nw4_121.resume
~~~

materializer 会校验 resume metadata；不匹配时会把旧 resume quarantine 成
`.resume.stale-...`，然后从 0 开始新 run。这是预期保护机制，但要区分“语义身份”和“执行参数”：

- input range、roles、speaker set、provider/model/load semantics 改变时，resume 变 stale 是合理的。
- batch_size、num_workers、prefetch、write_workers、write_prefetch、commit_samples 这类执行参数
  不应改变 resume identity；anydataset 已调整为忽略这些 execution config。
- 当前 Qwen-TTS run 为了保持老 resume 可用，load option 使用 `dtype=bfloat16`。改成
  `torch_dtype=bfloat16` 会改变 provider state/fingerprint，并且 transformers 会提示
  `torch_dtype` deprecated；除非决定重新物化或明确迁移 fingerprint，否则不要在正式 run 中切换。
- 运行中的 Python 不会热加载 anydataset/workspace 的 git 更新；需要新逻辑生效时必须先停 job，再
  `git pull --ff-only`，然后用同一语义参数 resume 验证。

## Monitoring

运行中正式 store 先看 hidden resume，而不是等最终输出目录完成。不要把历史 PID 当成固定值；
先用 wrapper 或脚本名定位当前进程，再看 log、resume 和 GPU：

~~~bash
ssh -o IPQoS=none -o BatchMode=yes -o ConnectTimeout=30 121 'bash -lc '\''
pgrep -af "scripts.wmt19.qwen_tts.speaker_grid|speaker_grid/waveform.sh" || true
tail -100 ${DYNAMIC_HOME}/debug/qwen_tts_jobs/*.log
wc -l ${STATIC_HOME}/datasets/wmt19/qwen_tts/speaker_grid/waveform/.train_0_10000_fa2_bs32_nw4_121.resume/fragments/.completed-indexes.jsonl 2>/dev/null || true
nvidia-smi -i 3
'\'''
~~~

日志里 /bin/sh: 1: sox: not found 目前只是 warning；Qwen-TTS/Opus store 能继续生成。若
后续需要依赖 sox CLI，再在对应 conda/runtime family 中显式安装并记录版本。
