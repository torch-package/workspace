# Workspace Jobs

`scripts/` contains the location-neutral Python entry points. WMT19 TTS prepare
work is split into three public entries: TTS waveform materialization
(`scripts.wmt19_tts.prepare`), codec-view materialization
(`scripts.wmt19_tts.codec_view`), and BPE training. Frame-code views use
`scripts.wmt19_tts.bpe`; the Qwen speaker-grid BiCodec semantic stream uses
`scripts.qwen_tts.bpe`. Common Voice tokenizer status/finalize operations use
`scripts.common_voice.tokenizer_view`. Jobs select subcommands where needed and
supply concrete launch defaults. `jobs/` contains location-neutral shell
launchers grouped by logical resource, processing stage, and launch variant.
Location profiles define path prefixes, `jobs/env.sh` resolves the actual
runtime environment, and each wrapper runs one shared Python entry point.

Common environment:

| Variable | Meaning |
| --- | --- |
| `WORKSPACE_ROOT` | The `workspace/` project root. |
| `REPOS_ROOT` | Parent directory containing `workspace/`, `third_party`, and experiment repos. |
| `LOCATION` | Resolved machine profile; when unset, `jobs/location.sh` follows the registry priority `us > hz > fudan`; currently only Fudan has concrete markers/profile defaults. |
| `WORKSPACE_CONDA_ENV` | Conda environment activated by `jobs/env.sh`; local runs default to `py312`, while Fudan requires a shared `/mnt/.../envs/<family>/conda` prefix. |
| `STATIC_HOME` | Resolved stable asset root. |
| `DYNAMIC_HOME` | Resolved training/debug output root. |
| `PYTHONPATH` | Prepends `workspace/src` and required `third_party` packages. |

At Fudan, `STATIC_HOME` and `DYNAMIC_HOME` are shared location roots on `/mnt`,
not per-server pami201/pami202 homes. Code checkout should also live on `/mnt`,
with the default shared checkout at `$DYNAMIC_HOME/repos/workspace`. Shared
runtime environments should use `py<version>-cu<version>` names, with an
optional purpose suffix only for a confirmed dependency conflict, not by server hostname. See
[`docs/dev-env.md`](../docs/dev-env.md) for the shared `/mnt` environment
contract.

Fudan does not have one implicit default family. Conda jobs must set the full
`WORKSPACE_CONDA_ENV` prefix. Composed venv jobs set
`WORKSPACE_SKIP_CONDA_ACTIVATE=1` and an executable shared `WORKSPACE_PYTHON`;
`jobs/env.sh` derives `WORKSPACE_ENV_HOME` from either runtime path.

Root `jobs/env.sh` is the only shared workspace environment entry. It activates
the selected conda environment, resolves `LOCATION` through `jobs/location.sh`
when unset, and uses the resolved location to fill workspace paths, cache
mirrors, and workspace-owned dataset defaults; currently only
`LOCATION=fudan` has concrete path defaults. It does not choose visible GPUs or
define downstream-project helpers. Each downstream project composes this entry
through its own `jobs/env.sh` and owns those launch defaults.
Do not put location-specific launch defaults in `scripts/`, and do not split
ordinary job wrappers by location.

Implemented wrappers:

```bash
jobs/common_voice/tokenizer/longcat.sh
jobs/wmt19_tts/base.sh
jobs/wmt19_tts/chunks.sh
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh
jobs/wmt19_tts/codec/longcat.sh
jobs/wmt19_tts/codec/dac.sh
jobs/wmt19_tts/codec/stable.sh
jobs/wmt19_tts/codec/unicodec.sh
jobs/wmt19_tts/filter/speech.sh
jobs/wmt19_tts/filter/translation.sh
jobs/wmt19_tts/filter/speech_translation.sh
jobs/wmt19_tts/bpe/longcat.sh
jobs/wmt19_tts/bpe/stable.sh
jobs/wmt19_tts/bpe/bicodec.sh
jobs/qwen_tts/speaker_grid/smoke.sh
jobs/wmt19_tts/qwen_speaker_grid/base.sh
jobs/wmt19_tts/qwen_speaker_grid/longcat.sh
jobs/wmt19_tts/qwen_speaker_grid/bicodec.sh
jobs/wmt19/filter/model_v1.sh
jobs/wmt19/filter/model_v2.sh
jobs/s2st/producer.sh
```

The Common Voice wrapper materializes the native AnyTrain LongCat token contract
selected by `CommonVoice(...).tokenize("longcat")`:

```bash
jobs/common_voice/tokenizer/longcat.sh --devices auto
```

It calls `scripts.common_voice.tokenizer_view finalize longcat`; use the Python
entry directly with the `status` subcommand for a read-only coverage check.

The WMT19 dynamic-view performance wrapper exercises the source-owned online
chain rather than the prepared legacy `base/` and codec-view workflows:

```bash
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh \
  --split 'train[:4]' \
  --device cuda:0
```

It writes a unique debug-root MOSS waveform store, publishes it, derives and
publishes the aligned LongCat store, and records online/finalize/ready-access
timings plus GPU telemetry. Use `--root` for a deliberate isolated run path and
`--resume` only when continuing that exact probe identity.

The synthetic S2ST wrapper runs exactly one factory per process:

```bash
CUDA_VISIBLE_DEVICES=0 jobs/s2st/producer.sh translation --batch-size 8
CUDA_VISIBLE_DEVICES=1,2 jobs/s2st/producer.sh tts
```

Each visible device becomes one replica, so a consuming project can change the
translation or TTS throughput by changing that factory's device list. The
wrapper uses `S2ST_TRANSLATION_PYTHON` or `S2ST_TTS_PYTHON` when set and otherwise
falls back to `WORKSPACE_PYTHON`; this keeps model-specific environments
separate without exposing them in the dataset declaration. Factory order and
exact upstream snapshots are enforced by workspace code. The wrapper does not
allocate the remaining visible devices or run codec: final S2ST snapshots
contain waveforms.

`jobs/streaming_s2st/producer.sh` is a deprecated WMT19-specific launcher kept
only for historical reproduction. New jobs must use `jobs/s2st/producer.sh`.

All workspace jobs source this single `workspace/jobs/env.sh` entry. It owns the
shared workspace runtime, location roots, and cache defaults. Project-specific
roots, dependency paths, model discovery, dataset overrides, and GPU selection
belong to the consuming project's environment or job wrapper.

Target CLI path contract:

| Option | Meaning |
| --- | --- |
| `--root` | WMT19 TTS dataset root containing `base/`, `longcat`, and other views. |
| `--bpe-root` | BPE artifact root; defaults to `$BPE_CACHE_DIR`, then `$STATIC_HOME/bpe`. |
| `--split` | Logical dataset split, defaulting to `train`. |

All WMT19 prepare and filter scripts use `--root` with the same meaning. The
BPE script also uses `--root` for its input dataset and keeps output on the
separate `--bpe-root` axis.

WMT19 filter reports are the first place to check runtime health before looking
inside cache internals:

| Field | Meaning |
| --- | --- |
| `logs_dir` | Per-run anydataset log directory; `run.json` records the filter runtime trace. |
| `elapsed_seconds` | Wall-clock time reported by anydataset for the apply call. |
| `base_count` | Number of source samples scanned before label selection. |
| `samples_per_second` | `base_count / elapsed_seconds`, useful for comparing filter predicates and worker settings. |
| `gpu` | Best-effort `nvidia-smi` telemetry summary for the stage; check `available`, `utilization_gpu_percent.mean`, memory, and power fields before publishing long-run results. |
| `metrics_jsonl` | Workspace copy of per-sample filter metrics for quick inspection. |

Native WMT19 model filters use `jobs/wmt19/filter/model_v1.sh` and
`jobs/wmt19/filter/model_v2.sh`. Both call `scripts.wmt19.filter`; v1 first uses the
lightweight accept partition, while v2 deliberately starts from raw WMT19. Select GPUs and
probe ranges at submission time, for example `--split 'train[:100000]' --devices cuda:0`.

The translation and speech single-stage wrappers write
`reports/translation_filter_summary.json` and
`reports/speech_filter_summary.json`. The chained wrapper writes
`reports/speech_translation/summary.json`, with the same observability fields
on each stage plus per-stage GPU CSV files (`gpu_translation.csv` and
`gpu_speech.csv`). GPU sampling defaults to 5 seconds and can be changed with
`--gpu-sample-interval`; use `<=0` only for local tests where utilization is
not part of the audit.

The Stable Codec wrapper selects the default posthoc preset
`1x46656_400bps`; its output is `stable-1x46656_400bps/`, never the legacy
native-FSQ `stable/` store. A later `--posthoc-bottleneck` argument in `"$@"`
selects another supported preset and therefore another preset-named sibling
store.

Debug BPE runs can keep their own artifact names by limiting samples:

```bash
jobs/wmt19_tts/bpe/longcat.sh --sample-limit 1000
```

Stable Codec BPE reads the materialized `stable-1x46656_400bps` code view and
writes a separate `stable_codec/` artifact namespace. Prepare that codec view
before training BPE:

```bash
jobs/wmt19_tts/bpe/stable.sh --sample-limit 1000
```

BiCodec BPE reads only the semantic stream from the materialized Qwen TTS
speaker grid. Acoustic speaker/style slots stay as raw structured IDs. The
artifact is stored under `bicodec/semantic/`:

```bash
jobs/wmt19_tts/bpe/bicodec.sh --sample-limit 1000
```

Qwen TTS speaker-grid smoke writes two text samples across two Qwen speakers and
exports grouped wav files under
`$DYNAMIC_HOME/debug/qwen_tts_speaker_grid_smoke/wavs`:

```bash
jobs/qwen_tts/speaker_grid/smoke.sh
```

WMT19 Qwen speaker-grid preparation expands each selected WMT19 sample into
source/target roles across two Qwen speakers. The default wrapper writes
10,000 WMT19 samples as 40,000 flat generated-audio rows in Ogg/Opus plus a
role/speaker manifest. At Fudan, `jobs/env.sh` defaults
`WMT19_QWEN_TTS_DATASETS_HOME` to `/mnt/pami201/zhuyin/datasets`; other
locations use `$STATIC_HOME/datasets`. The Qwen speaker-grid resource contract
in `zhuyin.datasets.qwen_tts_grid` owns the default store suffixes, variant
and manifest filenames. The wrapper writes under
`$WMT19_QWEN_TTS_DATASETS_HOME/wmt19_qwen_tts_speaker_grid/train_0_10000`
unless `WMT19_QWEN_TTS_SPEAKER_GRID_ROOT` overrides it. The production
wrapper defaults are tuned for Fudan A100 40GB runs; keep the concrete
GPU/batch benchmark notes in [`docs/fdu-remote.md`](../docs/fdu-remote.md):

```bash
jobs/wmt19_tts/qwen_speaker_grid/base.sh
```

The derived LongCat and BiCodec stores preserve the complete flat grid and copy
the same role/speaker manifest. They are loaded through the same row/column/full
grid interface as waveform; only the selected `AudioView` changes:

```bash
jobs/wmt19_tts/qwen_speaker_grid/longcat.sh
jobs/wmt19_tts/qwen_speaker_grid/bicodec.sh
```
