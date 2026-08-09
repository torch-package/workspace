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

Fudan dataset publication status lives in `docs/fdu-assets.md`. Treat that file
as the asset registry before changing loader defaults, publishing selections, or
promoting staging stores into canonical roots.

Qwen-TTS 大 store 默认放到容量更大的 /mnt/pami201：

~~~bash
export QWEN_TTS_DATASETS_HOME=/mnt/pami201/zhuyin/datasets
~~~

Fudan filter cache 的位置拓扑由 `zhuyin.env.filter_cache_roots()` 导出：

~~~text
/mnt/pami202/zhuyin/anydataset/cache/filters  # canonical ANYDATASET_HOME root
/mnt/pami201/zhuyin/anydataset/cache/filters  # historical generations
~~~

第一项仍是 AnyDataset 的唯一规范写入根；第二项只供 workspace observer 和其他观察工具发现
历史 generation，不参与普通 filter 加载。具体观察工具不得重复维护这组 pami 路径。

WMT19 MOSS 动态视图按 `docs/datasets/wmt19.md` 发布到
`$STATIC_HOME/datasets/wmt19/moss_tts/{waveform,longcat}/<split>`；不要使用已删除 loader 的
`wmt19_tts/{base,longcat,...}` 目录。/mnt/pami202 容量紧张，只适合代码 checkout、日志和
debug 输出；不要把正式 Qwen-TTS audio store 写到 /mnt/pami202。

## Host Scheduling Notes

144 是 8 张 RTX 4090 机器，优先承接单卡 CUDA 任务，尤其是可以按 `offset/limit` 拆 shard 的
数据生成、codec view、特征抽取和单卡 smoke。这样可以把 121/125 等更适合多卡或 A100 显存需求的
机器留给 DDP/NCCL 任务。

2026-07-31 在 144 上验证到本机 NCCL 初始化异常：

- `/home/zhuyin/anaconda3/envs/py312`：Torch `2.9.0+cu129`、NCCL `2.27.5`，单进程单 GPU
  `init_process_group("nccl")` 直接 `SIGSEGV`。
- `/home/zhuyin/anaconda3/envs/py39`：Torch `2.8.0+cu128`、NCCL `2.27.3`，同样单进程单 GPU
  NCCL `SIGSEGV`。
- 2 进程 `gloo` all-reduce 正常，说明 `torchrun`、rendezvous 和普通多进程路径不是主因。
- `NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1` 未能修复，且单进程 NCCL 也崩，因此不像是纯多卡
  P2P/IB 路径问题；更像 144 当前 driver / CUDA runtime / NCCL 组合或驱动状态异常。

在 144 重启、重载 NVIDIA driver 或重新固定 runtime family 并重新通过 NCCL smoke 前，不要把
DDP/NCCL 正式任务放到 144。需要利用 144 多张卡时，优先提交多条互相独立的单卡 shard job，而不是
一个多卡 NCCL job。

## Shared Runtime Inventory

共享环境的命名、激活和维护契约见 [`dev-env.md`](dev-env.md)。canonical family 直接发布在
`/mnt/pami202/zhuyin/dynamic/envs/`，名称使用 `py<version>-cu<version>[-用途]`，不再包含
`fudan`、框架版本或 GPU capability。

2026-08-06 已完成 canonical 迁移。Conda shebang、venv 配置、脚本和动态库中的历史 prefix
均已重定位，旧兼容入口、非便携环境和无 CUDA 维度的旧 cache 已删除。新 job 和文档只使用
`dynamic/envs/<family>`。

当前主环境：

| Family | Prefix | Runtime | Verified hosts |
| --- | --- | --- | --- |
| `py39-cu121` | `/mnt/pami202/zhuyin/dynamic/envs/py39-cu121/conda` | Python 3.9, Torch `2.4.0+cu121`, Stable Codec, flash-attn | `121` A100、`122` RTX 2080 Ti、`144` RTX 4090 |
| `py312-cu124` | `/mnt/pami202/zhuyin/dynamic/envs/py312-cu124/conda` | Python 3.12, Torch `2.5.1+cu124`, Transformers 4.51.3, BiCodec, flash-attn | `121` A100、`144` RTX 4090、`145` RTX 4090 D |
| `py312-cu129` | `/mnt/pami202/zhuyin/dynamic/envs/py312-cu129/venv` | Python 3.12, Torch `2.9.0+cu129`, TensorFlow 2.20, Transformers 4.57.3, Bicleaner AI 3.6 | `125` RTX 3090、`144` RTX 4090 |
| `py312-cu129-moss-tts` | `/mnt/pami202/zhuyin/dynamic/envs/py312-cu129-moss-tts/conda` | Python 3.12, Torch `2.9.0+cu129`, isolated Transformers 5.0.0 MOSS-TTS runtime | `121` A100、`144` RTX 4090 import smoke |

额外的明确隔离入口包括 `py39-cu121-stable-train` 和
`py312-cu124-bicodec-glm4-debug`。

WMT19 动态链和通用 synthetic S2ST 的 MOSS backend 使用该隔离 Transformers 5.0.0 runtime。
环境变更前后的 `pip freeze`、安装日志和导入验证记录保存在 family 的
`maintenance/2026-08-06-transformers-5.0.0/`。

旧 Stable `sm80`/`sm89` 基础环境的包清单和 flash-attn binary 完全一致，新 `py39-cu121`
统一指向其中一份。旧 BiCodec 环境发生过真实依赖漂移；新 `py312-cu124` 选择包含较新训练依赖和
Transformers 4.51.3 的版本，并已在 A100、RTX 4090 上交叉验证；Transformers 4.46.2 的旧环境
已删除。

### WMT19 Filter

WMT19 `model_v2` 过滤使用通用 `py312-cu129`。Bicleaner 和 TensorFlow 可以与该环境中的
Torch 共存，因此不增加 Bicleaner 用途后缀：

```text
/mnt/pami202/zhuyin/dynamic/envs/py312-cu129
```

Runtime 包含 Python 3.12.12、TensorFlow 2.20.0、Bicleaner AI 3.6、`tf_keras 2.20.1`、
Transformers 4.57.3 和 Hugging Face Hub 0.36.2。family 内固定
`bitextor/bicleaner-ai-full-en-zh` checkpoint cache；venv 继承隔离的共享 MOSS base 中的
Python、Torch 和 NVIDIA 用户态库，但由 overlay 提供 Transformers 4 和 Bicleaner 依赖：

```text
/mnt/pami202/zhuyin/dynamic/envs/py312-cu129-moss-tts/conda/bin/python
```

2026-08-06 已在 `125` 的 6 张 RTX 3090（`sm86`）上验证 TensorFlow 能看到全部 GPU，并完成
单条 Bicleaner GPU 真实推理；同一环境也已在 `144` 验证 Torch 和 TensorFlow 同时看到 GPU。
激活方式：

```bash
BASE=/mnt/pami202/zhuyin/dynamic/envs/py312-cu129-moss-tts/conda
FAMILY=/mnt/pami202/zhuyin/dynamic/envs/py312-cu129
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

`TF_USE_LEGACY_KERAS=1` 必须在 Python 启动前设置，否则 Bicleaner generator 会走 Keras 3
`PyDataset`，与 Transformers legacy TensorFlow model 使用的 `tf_keras` data adapter 冲突。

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

如果 GPU 列表为空，先检查 `LD_LIBRARY_PATH` 是否包含 shared base 下的 `nvidia/*/lib`；不要退回
host-local Python，也不要原地修改已验证的核心 runtime 组合。

共享包缓存：

- PyTorch cu121 / Python 3.9 wheels：`/mnt/pami202/zhuyin/dynamic/envs/wheelhouse/cu121-py39`。
- PyTorch cu124 / Python 3.12 wheels：`/mnt/pami202/zhuyin/dynamic/envs/wheelhouse/cu124-py312`。
- pip cache：`/mnt/pami202/zhuyin/dynamic/envs/cache/pip`。

激活时使用完整 prefix，例如：

```bash
conda activate /mnt/pami202/zhuyin/dynamic/envs/py312-cu124/conda
```

## Synthetic S2ST Factory Probe

The 2026-08-08 A100 probe verified one spawned model process and one disjoint
physical-snapshot partition per visible GPU. Three Qwen TTS processes reached
about `2.60x` the old three-thread throughput. On a four-GPU allocation, use one
translation GPU and three TTS GPUs when both factories must overlap; translation
can otherwise run intermittently because one GPU still advances snapshots
faster than three TTS GPUs consume them.

Keep `S2ST_NUM_WORKERS` independently configurable. The current Qwen TTS result
shows no benefit from increasing it from `0` to `2`, so `0` remains the A100
default until a larger or reference-audio workload demonstrates otherwise.
Final snapshot assembly intentionally uses one owning process after model
workers exit; this avoids waveform tensor IPC and NAS temporary-part cleanup.

Report cold model load, warm model load and generation stage separately. The
observed three-model TTS load changed from about 592 seconds on cold shared
storage to 30 seconds after warm-up. The old unbatched `0.098 pair/s` result is
only a process-scaling baseline; it must not be used for production snapshot
estimates. Full configuration, limitations and per-worker evidence are in
[`006-s2st-factory-process-scaling.md`](experiments/results/006-s2st-factory-process-scaling.md).

The S2ST TTS producer now defaults to `batch_size=128` and recursively splits
source or target waveform batches on CUDA OOM while preserving row order. A
direct fixed-text backend probe reached batch 168 on a shared A100 before batch
192 OOMed under about 6.1 GiB of unrelated allocations. Treat 128 as the
production starting point; 168 is a tuning ceiling for this workload, not a
portable default across GPU sizes or text-length distributions.

Cross-host S2ST producers must be launched through `jobs/s2st/producer.sh`,
which sources `jobs/env.sh` and resolves the shared
`ANYDATASET_HOME=/mnt/pami202/zhuyin/anydataset`. Running the Python module
without that environment can publish decisions into a host-local cache; a
downstream factory on another host will then correctly report `idle` or
`waiting`. AnyDataset `d8a0262` makes new S2ST catalog identities independent
of host-local filesystem device/inode metadata and validates legacy catalogs
with their content digests, so snapshots published on one Fudan host can be
read on another.

The complete production order is `source -> translation -> translation_filter
-> speech -> speech_filter`. The two generated-stage filters are separate jobs:

- `translation_filter` uses canonical language metadata with the lightweight
  AnyDataset translation rules and may run on CPU.
- `speech_filter` uses Whisper large-v3 plus pinned
  `tarepan/SpeechMOS:v1.2.0` UTMOS22 on an explicitly visible GPU. Torch Hub
  model code is enabled only for this pinned repository identity. Run it with
  `S2ST_SPEECH_FILTER_PYTHON` set to the shared `py312-cu129` runtime; its
  openai-whisper and Torch caches stay under that shared runtime family.

Both filters publish metrics-backed decision windows. They do not rewrite the
translation or waveform stores: `translation.load()` selects translation
`accept`, while `speech.load()` intersects translation and speech `accept` by
the stable S2ST pair id. Inspect `review` and `reject` from the same filter
generation rather than rerunning either model.

The end-to-end three-GPU probe at `725790e` assigned 128 source families to
each process. Every process used one source batch and one target batch, with no
OOM. Worker generation took 73-75 seconds for 384 pairs in aggregate
(`5.10 pair/s`); final assembly brought the controller stage to 141 seconds
(`2.7246 pair/s`). Peak allocated memory was 31.49 / 23.53 / 23.53 GiB, so
identical row counts do not imply identical memory pressure. A separate
two-GPU run assigned 192 rows to each process: source and target both logged
`192 -> 96 + 96` on both GPUs and the complete snapshot still published.
Keep 128 as the shared-A100 default and rely on splitting for outlier batches;
do not use 192 as a steady-state setting merely because recovery succeeds.

At full batches, one translation worker generated 384 pairs in 66 seconds
(`5.81 pair/s`) and three TTS workers generated them in 73-75 seconds, so
`1 translation : 3 TTS` remains the closest fixed compute-stage allocation.
The public 8-source initial snapshot and 256-source increments still provide
faster first publication and bounded retries. A 10,000-pair snapshot now
projects to roughly one hour rather than 28 hours, but store size and owning
process final assembly remain reasons to prefer smaller publication units.

On a clean RTX 3090 on `125`, use these S2ST starting parameters for the
canonical Qwen profiles:

~~~text
translation: batch_size=256, num_workers=0
tts:         batch_size=80,  num_workers=0, max_new_tokens=96, temperature=0.7
~~~

The native translation sweep reached `254.49 sample/s` at batch 256 with
3.48 GiB peak allocated memory. Batch 256 is also the largest useful batch for
one default 256-source increment on one GPU. The native TTS sweep reached its
best measured point at batch 88 (`5.00 sample/s`), while batch 96 OOMed during
speech-tokenizer decode after 23.19 GiB in-use memory. Batch 80 is the production
recommendation because it leaves room for text and waveform length variance;
batch 88 is a clean-card tuning ceiling. Recursive OOM splitting must remain
enabled.

These rates exclude source freezing, store reads and owning-process snapshot
assembly. The native benchmark cannot select `num_workers`; `0` remains the
compute-bound Qwen recommendation because the controlled A100 factory sweep
found no gain at 2 workers. Use 2 only after an end-to-end profile on the target
root shows physical input reads stalling the model process. Full tables and the
96-OOM boundary are recorded in
[`006-s2st-factory-process-scaling.md`](experiments/results/006-s2st-factory-process-scaling.md).

On clean RTX 2080 Ti 11GB cards on `122`, use these conservative S2ST starting
parameters for the same canonical profiles:

~~~text
translation: batch_size=128, num_workers=0
tts:         batch_size=16,  num_workers=0, max_new_tokens=96, temperature=0.7
~~~

The end-to-end 384-pair probe at workspace `088dc4c` used one translation GPU
and three TTS GPUs. Translation generated 384 pairs in 70.99 seconds at 4.40
GiB peak allocated memory; its controller stage was 124.54 seconds after final
assembly. TTS assigned 128 pairs to each GPU and took 476-504 seconds per
worker, with 6.58 GiB peak allocated and about 9.27 GiB live card use. All
three cards sustained roughly 70-75% SM utilization and completed batch 16
without an OOM split. TTS final assembly brought its controller stage to
611.08 seconds.

Batch 128 and 16 are the best settings validated on this device, not proven
OOM ceilings. Translation does not have the TTS recursive split fallback, so
do not raise its batch without an isolated probe. TTS has only about 1.7 GiB
of live headroom at batch 16; keep split recovery enabled and prefer another
card over forcing batch 24. `num_workers=0` remains recommended because the
model workers stayed compute-bound and the physical input reader did not
stall. The same run resumed state written on `145`, published from `122`, and
was immediately readable on `145`, validating the shared path across hosts.

The first 10k longrun attempt at `f37a631` exposed two lifecycle costs that the
bounded decision design now separates. The old translation invocation first
completed all `25,984,574` WMT19 lightweight filter decisions in `11,904s`
before publishing an 8-pair source snapshot. The model worker then generated
all 8 translations in `17.79s`, acknowledged backend close, but remained alive
past the parent's 30-second process join and was incorrectly reported as hung;
the translation snapshot was therefore not published. New runs must advance
the CPU `decisions` factory explicitly and may consume each committed decision
prefix immediately. A model worker that has already sent `_WorkerClosed` may be
force-reaped after the grace period without failing its completed stage. The
failed supervisor is no longer active; do not treat its PID file as a running
allocation.

## Qwen-TTS WMT19 Speaker-Grid Job

生产入口：

~~~bash
LOCATION=fudan \
CUDA_VISIBLE_DEVICES=3 \
QWEN_TTS_DATASETS_HOME=/mnt/pami201/zhuyin/datasets \
QWEN_TTS_SPEAKER_GRID_ROOT=/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000_fa2_bs32_nw4_121 \
QWEN_TTS_BATCH_SIZE=32 \
QWEN_TTS_NUM_WORKERS=4 \
QWEN_TTS_WRITE_WORKERS=2 \
QWEN_TTS_WRITE_PREFETCH=4 \
QWEN_TTS_COMMIT_SAMPLES=64 \
jobs/wmt19/qwen_tts/speaker_grid/base.sh \
  --attn-implementation flash_attention_2
~~~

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

正式 store 的 resume 状态在 hidden path 下，例如：

~~~text
/mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/.train_0_10000_fa2_bs32_nw4_121.resume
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
pgrep -af "prepare_qwen_tts_speaker_grid.py|wmt19/qwen_tts/speaker_grid/base.sh" || true
tail -100 /mnt/pami202/zhuyin/dynamic/debug/qwen_tts_jobs/*.log
wc -l /mnt/pami201/zhuyin/datasets/wmt19/qwen_tts/speaker_grid/waveform/.train_0_10000_fa2_bs32_nw4_121.resume/fragments/.completed-indexes.jsonl 2>/dev/null || true
nvidia-smi -i 3
'\'''
~~~

日志里 /bin/sh: 1: sox: not found 目前只是 warning；Qwen-TTS/Opus store 能继续生成。若
后续需要依赖 sox CLI，再在对应 conda/runtime family 中显式安装并记录版本。
