# Workspace Jobs

`scripts/` contains the location-neutral Python entry points. WMT19 speech uses
the source-owned `WMT19().synthesize(...).tokenize(...)` chain; the retained
`scripts.wmt19_tts.dynamic_view` entry only benchmarks that lifecycle. The Qwen
speaker-grid BiCodec semantic stream uses `scripts.wmt19.qwen_tts.bpe`. Common Voice tokenizer status/producer operations use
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
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh
jobs/wmt19_tts/bpe/bicodec.sh
jobs/wmt19/qwen_tts/speaker_grid/smoke.sh
jobs/wmt19/qwen_tts/speaker_grid/base.sh
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
jobs/wmt19/filter/model_v1.sh
jobs/wmt19/filter/model_v2.sh
jobs/s2st/producer.sh
```

The Common Voice wrapper materializes the native AnyTrain LongCat token contract
selected by `CommonVoice(...).tokenize("longcat")`:

```bash
jobs/common_voice/tokenizer/longcat.sh --device cuda:0
```

It calls `scripts.common_voice.tokenizer_view produce longcat`; use the Python
entry directly with the `status` subcommand for a read-only coverage check.

The WMT19 dynamic-view performance wrapper exercises the source-owned online
chain:

```bash
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh \
  --split 'train[:4]' \
  --device cuda:0
```

It writes a unique debug-root MOSS waveform store, publishes it, derives and
publishes the aligned LongCat store, and records producer/ready-access
timings. Use `--root` for a deliberate isolated run path and
`--resume` only when continuing that exact probe identity.

The synthetic S2ST wrapper runs exactly one factory per process. Keep device
groups and factory options separate, then compare the profile files before
choosing a production ratio:

```bash
S2ST_FACTORY_OPTIONS_JSON='{"batch_size":1024,"device":"cpu","commit_samples":8}' \
S2ST_NUM_WORKERS=2 \
jobs/s2st/producer.sh source
S2ST_FACTORY_OPTIONS_JSON='{"batch_size":16}' \
S2ST_NUM_WORKERS=2 \
CUDA_VISIBLE_DEVICES=0 jobs/s2st/producer.sh translation
S2ST_FACTORY_OPTIONS_JSON='{"batch_size":1024,"device":"cpu"}' \
jobs/s2st/producer.sh translation_filter
S2ST_FACTORY_OPTIONS_JSON='{"batch_size":128,"max_new_tokens":96,"temperature":0.7}' \
S2ST_NUM_WORKERS=2 \
CUDA_VISIBLE_DEVICES=1,2,3 jobs/s2st/producer.sh speech
S2ST_FACTORY_OPTIONS_JSON='{"batch_size":1}' \
CUDA_VISIBLE_DEVICES=4 jobs/s2st/producer.sh speech_filter
```

The `source` factory publishes at most one bounded decision window for each
unique source input before freezing accepted rows. `translation_filter` and
`speech_filter` publish metrics-backed decisions over their complete generated
candidate universes; public readers intersect their `accept` selections by
stable pair id. Each visible translation or speech device becomes one spawned
process with one model replica and a disjoint physical-snapshot partition.
`S2ST_NUM_WORKERS` sets physical input workers independently for every factory. Speech `batch_size` controls source
and target waveform batches and defaults to 128; a CUDA OOM recursively splits
the batch into ordered halves after clearing the CUDA cache. Final snapshot
assembly starts only after the device processes release their models and uses
one owning writer process. A consuming project can change factory throughput by
changing that factory's device list, batch size and worker count. The wrapper
uses `S2ST_SOURCE_PYTHON`, `S2ST_TRANSLATION_PYTHON`,
`S2ST_TRANSLATION_FILTER_PYTHON`, `S2ST_TTS_PYTHON` or
`S2ST_SPEECH_FILTER_PYTHON` when set and otherwise falls back to
`WORKSPACE_PYTHON`; this keeps
model-specific environments separate without exposing them in the dataset
declaration.
Factory order and exact upstream snapshots are enforced by workspace code. The
wrapper does not allocate the remaining visible devices or run codec: final
S2ST snapshots contain waveforms. Each invocation appends performance data to
`<S2ST_ROOT>/profiles/{decisions,translation,tts}.jsonl`, including factory
options, worker counts and completion details. Model-factory records also
include physical and local devices, load/stage timings, pairs/sec and peak
allocated memory.

All workspace jobs source this single `workspace/jobs/env.sh` entry. It owns the
shared workspace runtime, location roots, and cache defaults. Project-specific
roots, dependency paths, model discovery, dataset overrides, and GPU selection
belong to the consuming project's environment or job wrapper.

Native WMT19 model filters use `jobs/wmt19/filter/model_v1.sh` and
`jobs/wmt19/filter/model_v2.sh`. Both call `scripts.wmt19.filter`; v1 first uses the
lightweight accept partition, while v2 deliberately starts from raw WMT19. Select GPUs and
probe ranges at submission time, for example `--split 'train[:100000]' --devices cuda:0`.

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
jobs/wmt19/qwen_tts/speaker_grid/smoke.sh
```

WMT19 Qwen speaker-grid preparation expands each selected WMT19 sample into
source/target roles across two Qwen speakers. The default wrapper writes
10,000 WMT19 samples as 40,000 flat generated-audio rows in Ogg/Opus plus a
role/speaker manifest. At Fudan, `jobs/env.sh` defaults
`QWEN_TTS_DATASETS_HOME` to `/mnt/pami201/zhuyin/datasets`; other
locations use `$STATIC_HOME/datasets`. The Qwen speaker-grid resource contract
in `zhuyin.datasets.wmt19.qwen_tts` owns the default store suffixes, variant
and manifest filenames. The wrapper writes under
`$QWEN_TTS_DATASETS_HOME/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000`
unless `QWEN_TTS_SPEAKER_GRID_ROOT` overrides it. The production
wrapper defaults are tuned for Fudan A100 40GB runs; keep the concrete
GPU/batch benchmark notes in [`docs/fdu-remote.md`](../docs/fdu-remote.md):

```bash
jobs/wmt19/qwen_tts/speaker_grid/base.sh
```

The derived LongCat and BiCodec stores preserve the complete flat grid and copy
the same role/speaker manifest. They are loaded through the same row/column/full
grid interface as waveform; only the selected `AudioView` changes:

```bash
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
```
