# ASR recovery (CoVoST2)

Sealed keep tables of mild on-policy ASR mistakes, joined to published CoVoST2
token views for **ASR recovery** (`ASR_COT`) and **S2TT CoT+** (`S2TT_COT`).

These are not the mainline `S2TT`+`full_cot` path. Mainline CoT has audio-only
context; recovery CoT+ adds a draft ASR hyp in context and still supervises
**gold** ASR (and gold MT for `S2TT_COT`). Draft hyp is never the label.

## Resource

```python
from zhuyin.datasets.asr_recovery import CoVoST2AsrRecovery

ds = CoVoST2AsrRecovery(
    split="train",
    source_lang="en",
    target_lang="zh-CN",
    revision="r53-46b-covost2-en-zh-strict-v1",
).load()
```

Sample roles:

| Role | Modality | Content | Used as |
|------|----------|---------|---------|
| SOURCE | AUDIO | glm4 semantic + bicodec global | prompt |
| SOURCE | TEXT | **gold** transcript | response label (ASR / CoT+ ASR step) |
| DEFAULT | TEXT | **draft** / false ASR hyp | prompt only (`asr_hyp`) |
| TARGET | TEXT | **gold** translation | response label (`S2TT_COT` MT step) |

## Seal layout

物理根由逻辑资产 `asr_recovery/covost2`（`parent: static`，
`relative: datasets/asr_recovery/covost2`）解析，资源模块追加
`<config>/<split>/<revision>`；显式 `root` 优先于 YAML 默认：

```text
<asset_root("asr_recovery/covost2")>/<config>/<split>/<revision>/
  manifest.json
  keep.jsonl
```

Seals (strict: phonetic_sub / proper_noun / deletion; unique index, eval_freeze out):

| 方向 | revision | n | note |
|------|----------|---|------|
| en→zh | `r53-46b-covost2-en-zh-strict-v1` | 4253 | full strict labels |
| zh→en | `r53-46b-covost2-zh-en-strict-v1` | ~1158 | no ZH G2P → deletion-only |

Generate/classify: `speech-to-speech/scripts/generate_unist_asr_recovery.py` + `jobs/088/`.
Seal: `speech-to-speech/jobs/088/14_seal_covost2_en_asr_recovery.sh` / `speech-to-speech/jobs/088/16_seal_covost2_zh_asr_recovery.sh`.

## Smoke

```bash
# speech-to-speech 仓库的 smoke 入口
speech-to-speech/jobs/088/15_smoke_asr_recovery_cot.sh
```

Hydra dataset config: `speech-to-speech/configs/datamodule/dataset/covost2_en_zh_asr_recovery.yaml`.
运行档位按目标环境选择，共享 runtime 索引由 `jobs/env.sh` 解析。

## Training hang

Bicodec s2tt07 fork (not LongCat 087): experiment
`train/s2st/emilia_asr_s2tt_mt_asr_recovery_s2tt07`, schedule
`speech-to-speech/docs/experiments/schedules/090-asr-recovery-hang-s2tt07.md`
(CoT vs CoT+ table), submit `speech-to-speech/jobs/090/02_submit_asr_recovery_s2tt07_8g_h100.sh`.
