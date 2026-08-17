# workspace

`workspace` 把位置、缓存和已发布资产的物理细节包装成稳定逻辑对象。普通调用方从
`zhuyin.<module>` 导入资源；生产流程使用 `python -m scripts...`；可提交任务只调用
`jobs/...` wrapper。

## 当前主线

WMT19 translation-to-speech 的当前生产主线是 Qwen `cycle_v3`：

```text
WMT19
  -> Qwen3 generated translation
  -> model-v2 translation accept selection
  -> Qwen3-TTS cycle_v3 paired waveform (vLLM-Omni)
  -> speech-quality decisions
  -> shared tokenizer views
  -> .quality("generated") read-time selection
```

`cycle_v3` 是 `provider="qwen"` 时的默认 lineage。`cycle_v2` 只保留为 PyTorch rollback，
`cycle_v1` 和 `random_v2` 只用于读取或复现历史资产；新任务不得把它们作为隐式默认值。

生产入口按阶段执行。下面是阶段映射，不是单个 shell 中顺序粘贴的脚本；translation、quality、
speech、speech-quality follower 和 tokenizer follower 可以是独立长跑进程：

```bash
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/qwen_tts/translation_speech.sh zh-en --device cuda:0
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0
```

消费端只构造逻辑对象，不隐式运行 producer：

```python
from anydataset import Lang
from zhuyin.datasets.wmt19 import translations

speech = (
    translations()
    .direction(source=Lang.ZH, target=Lang.EN)
    .synthesize("qwen")  # cycle_v3
)
accepted_speech = speech.quality("generated").load()
accepted_tokens = speech.quality("generated").tokenize("bicodec").load()
```

speech-quality wrapper 虽然沿用 `audit.sh` 文件名，但主线 `follow` 子命令会持续发布新 waveform
对应的 quality decision；`audit --samples N` 用于固定前缀验收，`status` 只读检查覆盖度。
`generated` 是可复用于任意合成语音 source 的 profile；WMT19 只负责把它绑定到当前 waveform
universe。`.quality("generated")` 在读取边界选择 `accept` rows，不复制 waveform 或 tokenizer store。

## 其他入口

```python
from zhuyin.datasets.common_voice import CommonVoice
from zhuyin.datasets.wmt19 import WMT19

english = CommonVoice(language="en", split="train").load()
wmt = WMT19(split="train").with_policy().load()
```

本仓库不提供顶层聚合导出。应使用 `zhuyin.datasets.wmt19.WMT19` 等二级模块入口，不从
`zhuyin` 或 `zhuyin.datasets` 导入具体资源。

## 文档入口

| 需要了解的内容 | 文档 |
| --- | --- |
| 公开模块、返回对象和最小调用 | [模块与调用入口](docs/modules.md) |
| WMT19 资源链、selection 和 identity | [WMT19 数据集契约](docs/datasets/wmt19.md) |
| Qwen `cycle_v3`、validation speech 和 speaker grid | [Qwen TTS speech](docs/datasets/wmt19/qwen_tts.md) |
| WMT19 translation-to-speech 生产阶段 | [Workflow](WORKFLOW.md) |
| job 参数、runtime profile 和运行说明 | [Workspace Jobs](jobs/README.md) |
| 环境、cache 和共享 runtime | [开发环境](docs/dev-env.md) |
| 复旦资产状态与远程运行 | [资产登记](docs/fdu-assets.md) / [远程 runbook](docs/fdu-remote.md) |

`docs/experiments/results/` 记录实验发生时的事实，不定义当前默认值；当前行为以上表中的公开
契约和 workflow 文档为准。
