# WMT19 TTS

WMT19/MOSS-TTS 的公开入口位于 `zhuyin.datasets.wmt19.moss_tts`。入口先选择
waveform、text 或 codec view，再通过 `.filter(...)` 绑定 WMT19 source 过滤规则，最后
`.load()` 打开逻辑对象。物理来源由 loader 私有选择，不改变 logical sample 契约。

目标公开接口：

```python
from zhuyin.datasets.online import max_duration, reject_replace
from zhuyin.datasets.wmt19 import moss_tts

# offline revision 名由 location / 调用方显式传入，不是 loader 预置常量
tts = moss_tts.waveform().filter("speech_translation_v1").load()
bicodec = moss_tts.codec(moss_tts.Codec.BICODEC).filter("speech_translation_v1").load()
longcat = moss_tts.codec(moss_tts.Codec.LONGCAT).filter("speech_translation_v1").load()
dac = moss_tts.dac().filter("speech_translation_v1").load()
stable = moss_tts.stable().filter("speech_translation_v1").load()
unicodec = moss_tts.unicodec().filter("speech_translation_v1").load()
store = moss_tts.waveform(root=moss_tts.dataset_root()).filter("speech_translation_v1").load()
bounded = moss_tts.waveform().filter(("speech_translation_v1", max_duration(20.0))).load()
explicit = reject_replace(
    moss_tts.waveform().filter("speech_translation_v1").load(),
    max_duration(20.0),
    name="wmt19_duration_le_20s",
)
```

参数规则：

- 显式传 `root`：读取该根目录下的标准 store。
- `root=None`：目前只实现 Fudan 默认来源，读取标准 store。
- 其他 location 不保留 dataset source 目录；启用时单独补齐 source 实现和测试。
- 非 Fudan location 临时读取已有标准 store 时传 `root=...`。
- `.filter(...)` 是统一过滤入口。省略时用当前 location 的默认规则（Fudan →
  `"speech_translation_v1"`）；未配置规则的 location 会 `RuntimeWarning` 点名该
  location。显式 `.filter(None)` 只用于审计/构建完整 store。

`root` 始终指 WMT19 TTS 数据集根目录，其下包含 `base/`、`bicodec/`、`longcat/`、`dac/`、
`stable-1x46656_400bps/` 等视图，不指向具体 view 目录。Stable Codec 视图的
目录名始终包含 quantizer preset。

BiCodec 视图统一使用 structured store schema：`{"semantic": Tensor, "global": Tensor}`。
`global` 是 fixed-length speaker/style slots，不是 frame-aligned acoustic stream。loader
只接受这两个精确字段，不在运行时把旧 `acoustic` 字段改名。

旧 store 必须写到新目录显式迁移；输入不会被原地修改，绑定旧 snapshot 的 WMT19/Qwen
selection 也不会复制，迁移后需要重新发布：

```bash
PYTHONPATH=src:../third_party/anydataset/src \
python -m scripts.anydataset_store.bicodec_global /data/old-bicodec /data/new-bicodec
```

## filter：offline 名与 online callable

过滤只有一个链式步骤 `.filter(...)`。离线/在线靠**值的类型**区分，不靠参数名：

| 值 | 类型 | 职责 | 例子 |
|---|---|---|---|
| offline 名 | `str` | 已发布质量分区，改 `__len__` | `"speech_translation_v1"` |
| online predicate | `callable` | 低拒绝率 CPU 安全网，替换不丢弃 | `max_duration(20.0)` |
| 序列 | `Sequence` | 按序应用；至多一个 offline 名 | `("speech_translation_v1", max_duration(20.0))` |
| `None`（显式） | — | 完整 store，跳过 location 默认 | 构建 / 审计 |
| 省略 `filter` | — | location 默认；未配置则 warning 点名 location | Fudan → `"speech_translation_v1"` |

主力质量筛选仍走 `scripts.wmt19_tts.filter` 物化 indices（目录仍叫
`selections/`）。在线过滤只读已物化 `Sample` 上的廉价 meta（例如
`AudioMeta.DURATION`），缺 meta 直接报错，不静默解码 waveform。拒绝率显著高于约
5% 时应做成新 offline revision，而不是加大 online buffer。

```python
from zhuyin.datasets.online import max_duration, reject_replace
from zhuyin.datasets.wmt19 import moss_tts

train = moss_tts.waveform().filter(("speech_translation_v1", max_duration(20.0))).load()

train = reject_replace(
    moss_tts.waveform().filter("speech_translation_v1").load(),
    max_duration(20.0),
    name="wmt19_duration_le_20s",
)
```

默认 TTS 入口：


```text
LOCATION=fudan  store://$STATIC_HOME/datasets/wmt19_tts/base:train
```

对应 workspace 入口：

```python
from zhuyin.datasets.wmt19 import moss_tts

dataset = moss_tts.waveform().filter("speech_translation_v1").load()
store = moss_tts.waveform(root=moss_tts.dataset_root()).filter("speech_translation_v1").load()
temporary = moss_tts.waveform(root="/data/wmt19_tts", split="dev").filter("speech_translation_v1").load()
```

默认 LongCat codec 视图：

```text
LOCATION=fudan  store://$STATIC_HOME/datasets/wmt19_tts/longcat:train
```

对应 workspace 入口：

```python
from zhuyin.datasets.wmt19 import moss_tts

bicodec = moss_tts.codec(moss_tts.Codec.BICODEC).load()
longcat = moss_tts.codec(moss_tts.Codec.LONGCAT).load()
dac = moss_tts.dac().load()
stable = moss_tts.stable().load()
unicodec = moss_tts.unicodec().load()
store_longcat = moss_tts.codec(moss_tts.Codec.LONGCAT, root=moss_tts.dataset_root()).load()
```

交互式检查入口：

```text
workspace/notebooks/datasets/wmt19_tts.ipynb
```

这个 notebook 会加载默认数据集、打印长度，并按 index 取具体 sample，检查 source/target
两侧 audio 的 `AudioView.LONGCAT` `[frame, codebook]` shape，并用 LongCat decoder
还原 source/target 波形供试听。

标准 store 需要默认路径且 `STATIC_HOME` 未设置时，`static_home()` 使用 Fudan
默认值并发 warning；`LOCATION` 缺失时会按 Fudan marker 探测，探测不到时仍回退
到 Fudan。路径解析不修改进程环境。

加载入口本身不写入第三方缓存变量。`HF_HOME`、`BPE_CACHE_DIR` 或
`ANYTRAIN_WHISPER_ROOT` 由具体脚本按需读取或由调用环境显式设置。临时使用其他标准 store
根目录时传 `root=...`。

## Store schema

标准 `base/` 和 codec view 只接受 provenance-capable 的 anydataset store schema v3。
filter cache identity 依赖 store provenance；schema v2 缺少 provenance，不能作为
speech / translation / speech-translation filter 的输入，也不通过 `legacy_policy="allow"`
绕过。loader 遇到 v1/v2 会明确报错，不在读取、过滤或训练过程中自动迁移，也不回退到旧
schema。这样不会把长时间复制、半成品发布或不完整 cache identity 隐藏在数据读取副作用里。

存量 v1 store 可以使用 anydataset 的离线迁移入口生成独立 v3 副本：

```bash
ROOT=$STATIC_HOME/datasets/wmt19_tts
STAGING=$STATIC_HOME/datasets/wmt19_tts-schema-v3-staging

PYTHONPATH=../third_party/anydataset/src \
python -m anydataset.store.maintenance migrate \
  "$ROOT/base" "$STAGING/base"
```

迁移期间冻结源 store 的 writer，并预留至少一份源 store 的额外空间。迁移完成后，在 staging
root 下只读引用对应 codec view，用 `moss_tts.waveform(root=...).load()` 和 `moss_tts.codec(..., root=...).load()`
验收 manifest、sample count、provenance 和真实 payload。验收通过后在同一文件系统内将原
`base/` 改名为回滚副本，再把 v3 目录改名为稳定的 `base/`；默认入口和 filter smoke 复验通过前
不要删除回滚副本。

schema v2 不能安全补迁到 v3：缺失的 provenance 无法从 payload 反推出可信来源。遇到 v2 时
应重新运行 prepare 物化 v3 store，而不是补兼容逻辑或静默放行 legacy 输入。

## 合成 TTS

WMT19 TTS 生成脚本位于 workspace：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.prepare
```

默认输出到 `$STATIC_HOME/datasets/wmt19_tts`。其中 `base` 是 source/target 文本和
FLAC 音频文件载荷的 TTS store；报告放在 `reports/` 下。物理 store 使用
`AudioView.FILE: FileBytes(..., ".flac")`，`moss_tts.waveform()` 以 bytes mode 读取并在
内存中解码成训练侧的 `AudioView.WAVEFORM`，不会建立 extracted-file cache。生成时以完整
sample 为发布单元：
脚本会先生成同一条样本的 source audio，再立刻把它作为 target 的 MOSS reference
生成 target audio，最后写出包含 source/target 文本与音频的 paired sample。target
阶段默认只取 source audio 前 8 秒作为 reference，避免 MOSS tokenizer 对长 reference
做二次编码时 OOM；不再物化单独的 `source-audio` 或 `target-audio-*` 中间 store。
可提交任务入口是：

```bash
jobs/wmt19_tts/base.sh
```

大规模合成不要一次性写到单个 `base` store。长跑时按 chunk 写到独立目录，并在成功后
清理文本中间 store：

```bash
jobs/wmt19_tts/base.sh \
  --root $STATIC_HOME/datasets/wmt19_tts_chunks/chunk-000000 \
  --offset 0 \
  --limit 10000 \
  --cleanup-work
```

50w 样本建议拆成 50 个 1w chunk。每个 chunk 可独立 resume；如果某个 chunk 失败，
重跑同一个 `--root` 即可继续未完成的 fragment。

如果希望“生成多少先用多少”，用 `--max-new-samples` 限制本次新增完整 paired samples，
并用 `--snapshot-store` 发布当前 dense prefix ready store：

```bash
jobs/wmt19_tts/base.sh \
  --root $STATIC_HOME/datasets/wmt19_tts_chunks/chunk-000000 \
  --max-new-samples 100 \
  --snapshot-store $STATIC_HOME/datasets/wmt19_tts_snapshots/chunk-000000/base
```

如果已有 materializer fragments，只想发布已完成前缀而不再加载 MOSS/GPU，使用
`--snapshot-only`：

```bash
jobs/wmt19_tts/base.sh \
  --root $STATIC_HOME/datasets/wmt19_tts_chunks/chunk-000000 \
  --snapshot-only \
  --snapshot-store $STATIC_HOME/datasets/wmt19_tts_snapshots/chunk-000000/base
```

`base` 最终 store 只在不传 `--max-new-samples` 的完整 finalize run 后变成 ready；
snapshot store 是可消费的临时 ready store。TTS materializer 默认每 32 条完整样本提交
一次 fragment，可用 `--tts-commit-samples` 调整落盘粒度。

TTS prepare 报告会同时写效率指标：`prepare_tts_summary.json` 的 `stage.gpu`
记录本次 `nvidia-smi` 采样摘要，原始采样写到 `reports/gpu_tts.csv`；
`stage.sample_metrics` 聚合 source synth、target synth、reference 准备和整条 paired
sample 的耗时，逐进程明细写到 `reports/tts_sample_metrics/run-*/provider_*.jsonl`，
provider load 事件写到同目录的 `events_*.jsonl`。GPU 采样默认每 5 秒一次，可用
`--gpu-sample-interval` 调整。`stage.gpu.overall` 包含模型加载和 materialization，
但不包含随后不使用 GPU 的 snapshot 发布；`stage.sample_metrics.end_to_end_seconds`
和 `stage.seconds` 则包含 snapshot，发布 snapshot 时另有 `snapshot_seconds`。
`stage.gpu.generation` 只统计首条 paired sample 开始到最后一条合成结束之间的采样，
并包含 batch 失败后 fallback 重试的实际墙钟成本；`stage.gpu.materialization` 还包含
fragment writer 完成前的时间。效率排查至少同时看
`sample_metrics.sample_pairs_per_materialization_second`、
`sample_metrics.source_rtf`、`sample_metrics.target_rtf`、
`sample_metrics.audio_seconds_per_materialization_second` 和
`gpu.generation.utilization_gpu_percent.mean`。`post_generation_materialization_seconds`
表示最后一对样本合成完成后等待 writer/commit 收尾的时间，不代表与生成重叠的全部写入成本。
prepare 在 provider load、source/target 生成、写入或 snapshot 阶段失败时，仍会把失败 phase、
已完成的阶段耗时和 GPU 时间窗写进 `reports/prepare_tts_failure.json`，然后重新抛出原异常。

长跑期间还会动态打印完整数据集的音频容量投影。当前 `base` 实际保存的是 FLAC；日志使用
每条已编码 FLAC 的真实字节数更新累计均值和 EMA，并同时报告：

- `raw`：生成时 waveform tensor 的原始字节量级。
- `wav16` / `wav24`：按配置的 PCM bit depth 估算 WAV payload。
- `flac`：实际写入 store 的编码 payload，是当前物理格式。
- `opus`：按与 Qwen TTS store 相同的 Ogg/Opus 参数稀疏实测 payload 大小。

source 和 target 分别维护累计均值与 EMA，父进程统一 tail 所有 GPU worker 的
`provider_*.jsonl`，再用 text store 的真实 paired sample count 投影最终容量。默认每个 worker
前四条 paired sample 做 warm-up，之后按稳定文本 hash 约每 64 条 probe 一次；Opus encoder
不可用时只在日志中标记，不会中断 TTS。控制项如下：

```bash
jobs/wmt19_tts/base.sh \
  --storage-log-interval 30 \
  --storage-ema-alpha 0.05 \
  --storage-opus-probe-every 64 \
  --storage-opus-compression-level 0.8
```

`--storage-log-interval 0` 只写最终投影，`--storage-opus-probe-every 0` 禁用 Opus
probe。逐次结构化结果写到
`reports/tts_sample_metrics/run-*/storage_projection.jsonl`，最终结果同时进入
`prepare_tts_summary.json` 的 `stage.storage`；失败时进入
`prepare_tts_failure.json` 的 `storage`。每种格式同时报告 payload bytes 和加入 anydataset
tar member header/512-byte 对齐后的 store bytes，并与当前文件系统剩余空间比较。
默认 `--max-shard-bytes` 为 1 GiB；它与 `--max-shard-samples` 同时生效，单个超大 payload
允许独占一个 shard，普通 shard 会在预计关闭后的 tar 大小超过上限前滚动。

`projected_*` 始终表示完整目标数据集的预计 footprint。每次 prepare run 使用独立 metrics
目录，因此断点续跑时 `observed_pairs` 只统计本次新生成的数据；此时
`estimated_remaining_*` 和磁盘 `fits` 会把旧 fragments 也按待写入计算，是有意保守的增量估计。
如果后续需要精确的 resume 增量，应由 anydataset 暴露公开 completed-count/status 契约后再接入，
workspace 不读取其私有 resume 文件。

## 准备 LongCat

LongCat 编码脚本消费 `base`，写出供 `moss_tts.codec(moss_tts.Codec.LONGCAT).load()` 读取的
`longcat` store。标准 store 的 codes 直接使用 anytrain codec 契约定义的
`[frame, codebook]` 整数 Tensor。旧的 dict 格式标准 store 不再兼容，需要重新物化：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.codec_view longcat
```

可提交任务入口是：

```bash
jobs/wmt19_tts/codec/longcat.sh
```

## 准备 DAC

DAC 脚本消费 `base`，写出供 `moss_tts.dac().load()` 读取的 `dac` store。该 store 保留
source/target 文本及语言信息，codes 使用统一的 `[frame, codebook]` 布局。默认使用官方
`44khz` / `8kbps` checkpoint；`n_quantizers` 在物化前固定，store 内始终保存完整、有序的
已配置码本。

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.codec_view dac
```

离线使用已有 checkpoint 时传 `--local-files-only`，需要其它官方配置时传
`--model-type`、`--model-bitrate` 或 `--n-quantizers`。可提交任务入口是：

```bash
jobs/wmt19_tts/codec/dac.sh
```

## 准备 Stable Codec

Stable Codec 脚本消费 `base`，默认使用 posthoc FSQ preset
`1x46656_400bps`，写出供 `moss_tts.stable().load()` 读取的
`stable-1x46656_400bps` store。该 store 保留 source/target 文本及语言信息，
并增加 `AudioView.STABLE`；它不依赖 location 专用 export。

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.codec_view stable
```

支持的其他 posthoc preset 可通过 `--posthoc-bottleneck` 显式选择，每个 preset
使用独立 sibling store：

```bash
python -m scripts.wmt19_tts.codec_view stable \
  --posthoc-bottleneck 2x15625_700bps
```

对应的非默认视图通过具名 loader 选择：

```python
from zhuyin.datasets.wmt19 import moss_tts
stable_700bps = moss_tts.stable(
    quantizer=moss_tts.StableQuantizer.FSQ_2X15625_700BPS,
).load()
```

旧 `stable/` 目录使用训练期 native FSQ `17^6 = 24,137,569`，它有量化约束，但没有
应用目标 posthoc preset。新 prepare 的 ready 检查和 loader 不会复用该产物；需要
用新 preset 重新物化。summary 文件同样包含 store identity，默认为
`reports/prepare_stable-1x46656_400bps_summary.json`。

可提交任务入口是：

```bash
jobs/wmt19_tts/codec/stable.sh
```

## 准备 UniCodec

UniCodec 脚本消费 `base`，写出供 `moss_tts.unicodec().load()` 读取的 `unicodec` store。
该 store 保留 source/target 文本及语言信息，codes 使用统一的
`[frame, codebook]` 布局；speech 默认使用 domain `0` 和 bandwidth id `0`。

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.codec_view unicodec
```

可提交任务入口是：

```bash
jobs/wmt19_tts/codec/unicodec.sh
```

## 质量过滤

质量过滤在同一个公开 Python 入口下有语音和翻译两个原子子命令，以及一个串联二者的组合子命令。它们都消费合成脚本
生成的 `base` store，不重新合成音频。

语音质量过滤检查合成音频的 UTMOS、ASR chrF、长度和峰值：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.filter speech
```

输出写到 `$STATIC_HOME/datasets/wmt19_tts/reports/speech_filter_summary.json` 和
`speech_quality_metrics.jsonl`。可提交任务入口是：

```bash
jobs/wmt19_tts/filter/speech.sh
```

语音过滤可额外用 `--max-duration-seconds` 设置 waveform 的绝对时长上限。该参数默认
为 `None`，因此现有 rule 和 cache identity 不会静默变化。启用时必须同时声明新的
`--filter-rule-name`；组合入口使用新的 `--speech-rule-name`。绝对时长上限与
`--max-seconds-per-text-unit` 相互独立，训练侧的 `4800` 等 sequence cost budget 也不是
秒数，不能直接作为这里的阈值。

例如，在审计得到 `$MAX_DURATION_SECONDS` 后运行新的组合规则：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.filter speech-translation \
  --max-duration-seconds "$MAX_DURATION_SECONDS" \
  --speech-rule-name wmt19_zh_en_tts_speech_quality_v3_duration_cap
```

该值会进入 speech profile、运行报告和 anydataset rule `content_id`；不同阈值不会复用
同一个 filter cache。旧默认规则在没有该参数时继续沿用原 cache identity。

翻译质量过滤检查 source/target 文本句对，输出 `accept` 和 `reject` 两档；默认训练选择是
`accept`：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.filter translation
```

输出写到 `$STATIC_HOME/datasets/wmt19_tts/reports/translation_filter_summary.json` 和
`translation_quality_metrics.jsonl`。需要调阈值时只重跑对应过滤脚本。可提交任务入口是：

```bash
jobs/wmt19_tts/filter/translation.sh
```

组合过滤入口按同一批规则串联两个缓存阶段，默认先跑更快的文本翻译过滤，再对保留
样本跑语音过滤；如需复用已有完整语音缓存，可传 `--order speech,translation`：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.filter speech-translation
```

组合报告写到 `$STATIC_HOME/datasets/wmt19_tts/reports/speech_translation/`，其中
`summary.json` 记录顺序、两个 rule name、各阶段 counts、速度字段
`elapsed_seconds/base_count/samples_per_second`、GPU 利用率摘要和最终选择数量；两阶段
metrics 分别写成 `translation_quality_metrics.jsonl` 和
`speech_quality_metrics.jsonl`，GPU 采样分别写成 `gpu_translation.csv` 和
`gpu_speech.csv`。可提交任务入口是：

```bash
jobs/wmt19_tts/filter/speech_translation.sh
```

GPU 采样默认每 5 秒调用一次 `nvidia-smi`，可用 `--gpu-sample-interval`
调整；传 `<=0` 会禁用采样。远端正式审计时需要同时看吞吐
`samples_per_second` 和 `stages[].gpu.utilization_gpu_percent.mean`、
`stages[].gpu.power_draw_w.mean` 等利用率字段；如果 `gpu.available=false`，
说明当前环境没有有效利用率日志，应先修运行环境或采样代码再发布 revision。

过滤脚本默认只写 anydataset filter cache 和报告；这还不是 loader 可默认读取的
offline revision。审计 `summary.json` 里的 counts、metrics 和 `final.cache_path` 后，再从
这个 ready cache 显式发布最终 selected indices：

```bash
PYTHONPATH=src:../third_party/anydataset/src:../third_party/anytrain/src \
python -m scripts.wmt19_tts.filter speech-translation \
  --publish-revision speech_translation_v1 \
  --publish-cache-path "$FINAL_CACHE_PATH"
```

发布结果写到
`$STATIC_HOME/datasets/wmt19_tts/selections/base/speech_translation_v1/train/`，包含
`indices.json`、`manifest.json` 和 `.ready`。manifest 绑定 base store snapshot、filter
policy 和最终 indices checksum；同名 revision 已存在但内容不同会直接报错，不做旧路径
兼容或静默覆盖。发布命令只读取指定 ready cache，不触发新的过滤计算。

如果 ready cache 使用了 `--max-duration-seconds`，发布时必须重复传入完全相同的
`--max-duration-seconds` 和 `--speech-rule-name`，并使用新的明确
`--publish-revision`。selection manifest 会把绝对时长上限写入 speech thresholds；不要
把带时长上限的结果发布到既有 `speech_translation_v1`。

LongCat 训练契约和 speech-to-speech 保持一致：source 和 target 两侧 audio 都包含
`AudioView.LONGCAT`，逻辑值统一为 `[frame, codebook]` Tensor，第 0 个 codebook 是
semantic code，其余 codebook 是 acoustic code。标准 store 的旧物理 dict 在 loader
边界不再转换，需要重新物化为 anytrain 统一 Tensor；需要文本或 waveform 时使用
`moss_tts.waveform().load()` 或 `moss_tts.text().load()`。

## LongCat BPE

可以直接用 workspace 脚本从默认 LongCat store 训练 speech-to-speech 使用的 BPE：

```bash
PYTHONPATH=src:../third_party/anytrain/src:../third_party/anydataset/src \
python -m scripts.wmt19_tts.bpe
```

可提交任务入口是：

```bash
jobs/wmt19_tts/bpe/longcat.sh
```

脚本默认从 `moss_tts.codec(moss_tts.Codec.LONGCAT, split="train").load()` 读取 source 和 target 两侧
完整 LongCat codes，并使用第 0 个 semantic codebook 训练 `anytrain.tokenizer.CodecBPE`
的 100k vocab。训练参数中
`vocab_size`、`min_frequency`、`show_progress` 和
`max_token_length` 对齐 `tokenizers.trainers.BpeTrainer`。输出根目录优先使用
`$BPE_CACHE_DIR`；未设置时写到 `$STATIC_HOME/bpe`，并写出
`longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192/{codec_bpe.json,meta.json,eval.json}`。
其中 `vocab_100k` 是目标 BPE vocab size，`codes_8192` 是 LongCat semantic codebook
大小。命令输出只保留 `artifact_dir`、`actual_vocab_size` 和 `eval` 压缩统计。

调试小样本可以显式限制 sample 数，避免污染正式 artifact 名：

```bash
PYTHONPATH=src:../third_party/anytrain/src:../third_party/anydataset/src \
python -m scripts.wmt19_tts.bpe --sample-limit 1000
```

Stable Codec BPE

Stable Codec BPE reads source/target codes directly from the materialized
`stable-1x46656_400bps` store. Prepare that view first; BPE training does not load
the Stable Codec model or re-encode waveform. The job keeps the artifact in a
separate namespace and uses the selected store's complete codebook contract:

```bash
jobs/wmt19_tts/bpe/stable.sh --sample-limit 1000
```

The default artifact is
`stable_codec/vocab_100k_minfreq_0_maxlen_none_codes_46656/`.

## Duration metadata 迁移

已有 store 可以在不重写 payload shard 的情况下补充 `AudioMeta.DURATION`。waveform
store 直接用采样点数和采样率计算秒数：

```bash
python -m scripts.anydataset_store.audio_duration waveform \
  "$STATIC_HOME/datasets/wmt19_tts/base"
```

codec store 使用已有 frame 数和固定 frame rate 计算秒数，迁移过程不加载 codec 模型：

```bash
python -m scripts.anydataset_store.audio_duration codec \
  "$STATIC_HOME/datasets/wmt19_tts/longcat" \
  --codec longcat

python -m scripts.anydataset_store.audio_duration codec \
  "$STATIC_HOME/datasets/wmt19_tts/stable-1x46656_400bps" \
  --codec stable

python -m scripts.anydataset_store.audio_duration codec \
  "$STATIC_HOME/datasets/wmt19_tts/unicodec" \
  --codec unicodec
```

脚本内注册的默认值是 LongCat 50 Hz、Stable Codec 25 Hz、UniCodec 75 Hz；若 store 使用不同 codec
契约，通过 `--frame-rate` 显式覆盖。默认只补缺失 metadata，原子替换
`samples.parquet`，并保留 `samples.before-duration.parquet` 备份。`--dry-run` 只统计
待迁移 audio item，不读取 payload。

代码里先通过 workspace 入口定位准确 artifact，再显式加载 tokenizer：

```python
from zhuyin.tokenizers.codec_bpe import codec_bpe, codec_bpe_path

path = codec_bpe_path()
bpe = codec_bpe(path)
```

`codec_bpe_path()` 的根目录按显式 `root`、`BPE_CACHE_DIR`、`$STATIC_HOME/bpe` 的顺序
解析，`artifact` 参数表示其中的稳定相对路径。vocab size、codebook size 和训练参数到
artifact 名的转换留在 BPE 训练服务。训练脚本使用 `--root` 指定输入 WMT19 TTS 数据集根，
使用 `--bpe-root` 指定输出 artifact 根，避免同一个参数同时表达输入和输出路径。
