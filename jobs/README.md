# Workspace Jobs

`scripts/` contains the location-neutral Python entry points. WMT19 speech uses
the source-owned `WMT19().synthesize(...).tokenize(...)` chain; the retained
`scripts.wmt19_tts.moss_longcat_probe` entry only benchmarks that lifecycle. The Qwen
speaker-grid BiCodec semantic stream uses `scripts.wmt19.qwen_tts.bpe`. Common Voice tokenizer status/producer operations use
`scripts.common_voice.tokenizer_view`. Jobs select subcommands where needed and
supply concrete launch defaults. `jobs/` contains location-neutral shell
launchers grouped by logical resource, processing stage, and launch variant.

`jobs/yodas/inventory.sh` builds the pinned metadata-only YODAS catalog. It
downloads only duration sidecars through the shared Hugging Face cache and
atomically reports acoustic versus text-sidecar-eligible coverage; it never
downloads audio archives.
Location profiles define path prefixes, `jobs/env.sh` resolves the actual
runtime environment, and each wrapper runs one shared Python entry point.
Fudan shared-runtime validation and physical defaults live in private
`jobs/_locations/<location>.sh` profiles; Fudan exposes a profile-to-runtime index. Callers do not source those files directly.

## Environment

Common variables:

| Variable | Meaning |
| --- | --- |
| `WORKSPACE_ROOT` | The `workspace/` project root. |
| `REPOS_ROOT` | Parent directory containing `workspace/`, `third_party`, and experiment repos. |
| `LOCATION` | Resolved machine profile; when unset, the shell registry follows its detection priority (`hz > fudan > local`). `fudan` declares the shared `/mnt` homes and `local` (the workstation default) declares its own local homes, so both resolve without extra overrides; explicit `STATIC_HOME` / `DYNAMIC_HOME` still win. Each location has its own document under `src/zhuyin/_locations/`. |
| `WORKSPACE_CONDA_ENV` | Explicit Conda runtime override. Local runs default to `py312`; a shared-runtime location resolves it from its own `by-profile/<id>` index, and only its `docs/<env>-remote.md` records concrete prefixes. |
| `WORKSPACE_PROFILE_ID` | Optional for generic interactive work; profile-bound wrappers set their required value. A shared-runtime location resolves this ID before activation when no explicit runtime override is supplied, then validates the matching manifest. |
| `STATIC_HOME` | Resolved stable asset root. |
| `DYNAMIC_HOME` | Resolved training/debug output root. |
| `PYTHONPATH` | Prepends `workspace/src` and required `third_party` packages. |

Every concrete prefix below comes from `src/zhuyin/_locations/<location>.yaml`.
`jobs/_locations/*.sh` reads the flat `marker` / `static` / `dynamic` scalars from
that document (the shell bootstrap runs before Python is available) instead of
restating any physical path.

At Fudan, `STATIC_HOME` and `DYNAMIC_HOME` are shared location roots on `/mnt`,
not per-server pami201/pami202 homes. Code checkout should also live on `/mnt`,
with the default shared checkout at `$DYNAMIC_HOME/repos/workspace`. Shared
runtime environments should use `py<version>-cu<version>` names, with an
optional purpose suffix only for a confirmed dependency conflict, not by server hostname. See
[`docs/dev-env.md`](../docs/dev-env.md) for the shared `/mnt` environment
contract.

Fudan does not have one implicit default family. Profile-bound jobs resolve
the location's `by-profile/<WORKSPACE_PROFILE_ID>` index (Fudan's concrete prefix is
recorded in `docs/fdu-remote.md`), which must
be a symlink directly to one verified Conda or venv prefix. Missing or malformed
entries fail before activation. Unprofiled jobs and explicit maintenance overrides
still select a full shared `WORKSPACE_CONDA_ENV`, or set
`WORKSPACE_SKIP_CONDA_ACTIVATE=1` with an executable shared `WORKSPACE_PYTHON`.
`jobs/env.sh` derives `WORKSPACE_ENV_HOME` from the selected runtime path.
An explicit `LOCATION=fudan` always selects this shared-runtime contract.
When `LOCATION` is unset, only the cluster markers select it; otherwise the
resolved location is `local`, which has no shared runtime and uses the local
`py312` environment.

Profile-bound shared-runtime jobs resolve
`<location env root>/by-profile/<WORKSPACE_PROFILE_ID>`. Each entry must be a
symlink directly to exactly one verified Conda or venv prefix. Unprofiled Fudan jobs require an explicit runtime override; explicit `WORKSPACE_PYTHON` and
`WORKSPACE_SKIP_CONDA_ACTIVATE=1` remain supported for maintenance and debug
jobs. Concrete prefixes, mirrors and per-location overrides are documented in
the matching `docs/<env>-remote.md`.

Root `jobs/env.sh` is the only shared workspace environment entry. It resolves
and exports `LOCATION` through the shell-only `jobs/location.sh` before choosing
or activating the selected conda environment, then delegates runtime lookup,
validation, checkout fallback, mirrors, and workspace-owned dataset defaults to
the private location profile; every implemented location has one.
It does not choose visible GPUs or
define downstream-project helpers. Each downstream project composes this entry
through its own `jobs/env.sh` and owns those launch defaults.
Callers set overrides before the first source. Re-sourcing an initialized
workspace environment does not reconfigure the active runtime, but it may switch
to another profile listed by that runtime manifest. A different-runtime profile
fails immediately.
Do not put location-specific launch defaults in `scripts/`, and do not split
ordinary job wrappers by location.

## Available Jobs

Implemented wrappers:

```bash
jobs/tts/cosyvoice.sh
jobs/tts/qwen.sh
jobs/tts/moss.sh
jobs/common_voice/tokenizer/longcat.sh
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh
jobs/qwen_tts/speaker_grid/smoke.sh
jobs/wmt19/qwen_tts/speaker_grid/waveform.sh
jobs/wmt19/qwen_tts/speaker_grid/bpe.sh
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
jobs/wmt19/qwen_tts/speaker_grid/glm4.sh
jobs/wmt19/qwen_tts/source_validation_speech.sh
jobs/wmt19/qwen_tts/translation_speech.sh
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh
jobs/wmt19/filter/model_v1.sh
jobs/wmt19/filter/model_v2.sh
jobs/wmt19/translation/qwen3.sh
jobs/wmt19/translation/probe.sh
jobs/wmt19/translation/filter/model_v2.sh
jobs/wmt19/translation/speech/produce.sh
jobs/wmt19/translation/speech/tokenize.sh
jobs/wmt19/translation/speech/audit.sh
```

## Cycle-v3 Mainline

The current WMT19 translation-to-speech mainline uses the Qwen-specific wrappers
and the default `cycle_v3` lineage. These are independent stage launchers, not one
sequential shell script; followers can remain live while upstream prefixes grow:

```bash
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/qwen_tts/translation_speech.sh zh-en --device cuda:0
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0
```

The provider-neutral speech wrapper defaults to the maintained MOSS-TTS profile;
Spark remains available explicitly. CosyVoice is retired with its Fudan
environment and is rejected by the wrapper. These providers are not the Qwen
`cycle_v3` production path documented above.

## Supporting Workflows

The TTS performance wrappers run one AnyTrain backend on the GPU range exposed
by the submitter and write a structured report below
`$DYNAMIC_HOME/debug/anytrain/tts-performance`. Each invocation measures cold
load time, first completed request latency, steady batch throughput, generated
audio realtime and board-level `nvidia-smi` telemetry. Run separate processes
for separate concurrency points so vLLM engine-core state cannot leak between
measurements:

```bash
jobs/tts/qwen.sh \
  --transformer-engine vllm_omni \
  --max-concurrency 4 \
  --batch-size 4 \
  --max-new-tokens 256
```

This is an offline, non-streaming API, so `first_completed_request.seconds` is
not TTFA. Model ids, revisions, engine kwargs and visible GPUs stay explicit at
submission time; the wrapper does not encode a machine profile.

The Common Voice wrapper materializes the native AnyTrain LongCat token contract
selected by `CommonVoice(...).tokenize("longcat")`:

```bash
jobs/common_voice/tokenizer/longcat.sh --language en --device cuda:0
```

It calls `scripts.common_voice.tokenizer_view produce longcat`; use the Python
entry directly with the `status` subcommand for a read-only coverage check.

The WMT19 dynamic-view performance wrapper exercises the source-owned online
chain:

```bash
jobs/wmt19_tts/dynamic/moss_longcat_probe.sh \
  --split 'train[:4]' \
  --devices cuda:0
```

It writes a unique debug-root MOSS waveform store, publishes it, derives and
publishes the aligned LongCat store, and records producer/ready-access
timings. Use `--root` for a deliberate isolated run path and
`--resume` only when continuing that exact probe identity.

## Runtime Profiles

All workspace jobs source this single `workspace/jobs/env.sh` entry. It owns the
shared workspace runtime, location roots, and cache defaults. Project-specific
roots, dependency paths, model discovery, dataset overrides, and GPU selection
belong to the consuming project's environment or job wrapper.

Profile-bound workflow wrappers select their required `WORKSPACE_PROFILE_ID`.
At Fudan the location profile selects the indexed runtime before Conda activation;
the caller only supplies an explicit `WORKSPACE_PYTHON` or `WORKSPACE_CONDA_ENV`
override for maintenance or an unpublished index. A pre-set profile ID must match the wrapper. The environment
entry validates `<sys.prefix>/.workspace-environment.json` and fails on a missing
manifest, another runtime/kind, an unlisted profile, or another Python executable.
Compatible profile IDs may share one prefix and one schema 2 manifest; schema 1
single-profile manifests remain accepted for existing deployments.
`LOCATION` selects roots, not package versions; installation belongs exclusively
to `environments/profiles/<id>/install.sh`. The WMT19 stage mapping is
`qwen_translation` for generated text, `translation_quality` for the model-v2
decision job, `vllm_omni` for Qwen `cycle_v3` speech synthesis,
`speech_quality` for the audit, and `longcat`/`bicodec`/`glm4` for tokenizer
production. `qwen_torch` is used only when an explicit `cycle_v2`, `cycle_v1`, or
`random_v2` lineage is selected; the retired `cosyvoice_vllm` profile is kept
only for historical registry compatibility. See [`WORKFLOW.md`](../WORKFLOW.md) for inputs, outputs, and
access requirements.

## Translation And Quality Decisions

Native WMT19 model filters use `jobs/wmt19/filter/model_v1.sh` and
`jobs/wmt19/filter/model_v2.sh`. Both call `scripts.wmt19.filter`; v1 first uses the
lightweight accept partition, while v2 deliberately starts from raw WMT19. Select GPUs and
probe ranges at submission time, for example `--split 'train[:100000]' --devices cuda:0`.

Generated WMT19 translations use a separate incremental model-v2 decision stage.
Run one process per direction while translation fragments continue to commit, and
open both growing accepted selections from a third process:

```bash
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch en-zh --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh read --branch both --samples 2
```

Both directions preserve canonical `SOURCE=zh` and `TARGET=en` roles, so they
share the pinned model-v2 rule while retaining independent decision generations.
The default decision window matches the translation materializer's fragment size,
so each durable translation fragment can become readable independently.
The filter scans each complete growing branch. New speech resources use its
committed `accept` selection as the materializer input, so rejected translations
do not reach TTS. The decision cache binding itself remains unchanged.

The provider-neutral translation-speech quality CLI reconstructs the same speech
resource used by production and tokenization, then evaluates the visible
waveform universe with pinned Whisper large-v3 and UTMOS22 metrics. The generic CLI
default remains CosyVoice3, so the current Qwen mainline always passes
`--provider qwen --qwen-lineage cycle_v3`. Legacy Qwen lineages must likewise be
named explicitly. `follow` is the long-running producer for growing waveform
branches; `audit --samples N` ensures and summarizes one fixed prefix; `status
--samples N` is read-only. Neither execution policy is part of decision identity. The decision identity
also includes the waveform provider contract, so a different TTS backend or
encoding view cannot reuse the same cache. Physical decision
production uses stable windows of at most 1,000 rows, so a run may publish beyond
an audit prefix and repeated runs append to the same growing selection:

```bash
jobs/wmt19/translation/speech/audit.sh status --branch both \
  --provider qwen --qwen-lineage cycle_v3 --samples 1000
jobs/wmt19/translation/speech/audit.sh audit --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 \
  --samples 1000 --device cuda:0
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
```

The matched-device performance analysis in
[`docs/experiments/results/013-wmt19-translation-speech-filter-performance.md`](../docs/experiments/results/013-wmt19-translation-speech-filter-performance.md)
recommends `batch_size=16`, `num_workers=1`, and `write_workers=1` on a clean
24 GB RTX 4090 D. True cross-sample Whisper batching sustained 2.45 pair/s and
55.6 valid audio seconds/s on the matched 32-pair probe. Batch 32 OOMed; keep
batch 16 as the production headroom point. The reader itself remained about
7.6x faster than the evaluator, and its single worker only prefetches decoded
samples; it does not duplicate the GPU predicate.

Both `audit` and `follow` publish the same reusable speech-quality decision view over the physical
speech store. `.quality("generated")` adds only this reusable profile; translation quality belongs to the
upstream selected speech resource. Every tokenizer follows that physical speech
universe and writes one shared full-universe store. A quality-bound tokenizer
projects speech-quality `accept` rows from the shared store by stable `sample_id`;
the filter does not change tokenizer path or input identity. The library form is
`translations().direction(source=..., target=...).synthesize(PROVIDER)` followed
by `.quality("generated").tokenize("longcat")` (or `bicodec`/`glm4`).

## Qwen Validation And Speaker Grid

BiCodec BPE reads only the semantic stream from the materialized Qwen TTS
speaker grid. Acoustic speaker/style slots stay as raw structured IDs. The
artifact is stored under `bicodec/semantic/`:

```bash
jobs/wmt19/qwen_tts/speaker_grid/bpe.sh --cell-limit 1000
```

Qwen TTS speaker-grid smoke writes two text samples across two Qwen speakers and
exports grouped wav files under
one isolated run under `$DYNAMIC_HOME/debug/qwen_tts_speaker_grid_smoke/`:

```bash
jobs/qwen_tts/speaker_grid/smoke.sh --devices cuda:0 cuda:1
```

The explicit list starts one isolated full-model replica per GPU; omit it to
use the GPUs already exposed to the job through the default `auto` request.

Native WMT19 Qwen validation speech skips generated translation and materializes the
3,981 official validation pairs directly. The launcher fixes the split and the shared
Vivian/Ryan pair-cycle assignment; device and bounded execution options remain submit-time
arguments:

```bash
jobs/wmt19/qwen_tts/source_validation_speech.sh --device cuda:0
```

It uses the `vllm_omni` profile and writes the canonical
`$STATIC_HOME/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation` store.

WMT19 Qwen speaker-grid preparation expands each selected WMT19 sample into
source/target roles across two Qwen speakers. The default wrapper writes
10,000 WMT19 samples as 40,000 flat generated-audio rows in Ogg/Opus plus a
role/speaker manifest. The Qwen resource always resolves its default below
`$STATIC_HOME/datasets`; Fudan exposes the larger physical store through the canonical
`$STATIC_HOME/datasets/wmt19/qwen_tts` symlink. The Qwen speaker-grid resource contract
is private to WMT19 Qwen and owns the default store suffixes, versioned semantic variant,
and manifest filenames. The wrapper writes under
`$STATIC_HOME/datasets/wmt19/qwen_tts/speaker_grid/waveform/train_0_10000_v2_<digest>`
using the resource-owned default. The production wrapper defaults are tuned for Fudan A100 40GB
runs; keep the concrete
GPU/batch benchmark notes in [`docs/fdu-remote.md`](../docs/fdu-remote.md):

```bash
jobs/wmt19/qwen_tts/speaker_grid/waveform.sh
```

This launcher owns the grid's split, source policy, bounds, roles, speakers,
and output/staging roots. Passing those semantic axes again on the command line
is an error; execution options such as device, batching, and worker counts are
still forwarded. Its fixed bounds are 0/10,000. Use the Python entry directly for an
isolated grid with different semantic axes.

The derived LongCat, BiCodec, and GLM4 stores preserve the complete flat grid and copy
the same role/speaker manifest. They are loaded through the same row/column/full
grid interface as waveform; only the selected `AudioView` changes:

Every stage resolves the shared semantic variant by default. For a deliberate isolated
store, pass `--input-root`, `--output-root`, and `--variant` directly to a tokenizer
wrapper; pass `--root` and `--variant` directly to the BPE wrapper. The tokenizer and BPE
CLIs own the published default variant.

```bash
jobs/wmt19/qwen_tts/speaker_grid/longcat.sh
jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh
jobs/wmt19/qwen_tts/speaker_grid/glm4.sh
```

## Translation Speech Providers And Tokenizers

The provider-neutral translation-speech producer defaults to MOSS-TTS. MOSS
generates source speech without a reference, then uses the generated source
waveform and source text for the paired target:

```bash
jobs/wmt19/translation/speech/produce.sh zh-en \
  --provider moss --device cuda:0
```

Pass `--devices cuda:0 cuda:1` to run one isolated full-model replica per GPU;
AnyDataset shards samples across those workers while each model runtime sees
`RANK=0` and `WORLD_SIZE=1`. This replica mode is separate from a vLLM-Omni
`deploy_config`, which places one model instance across multiple visible GPUs.
The default Qwen `cycle_v3` lineage uses this replica contract with vLLM-Omni concurrency 4,
`gpu_memory_utilization=0.45`, and pair batch 4. It does not set
`max_new_tokens`, so production does not truncate speech to the benchmark limit.

CosyVoice2/3 provider selection is retired with the removed environment. The canonical
`jobs/wmt19/qwen_tts/translation_speech.sh` wrapper always passes
`--provider qwen`; the resource contract owns the canonical selected-input
`cycle_v3` vLLM-Omni lineage. Select `cycle_v2` for the retained PyTorch
selected-input store, or select `cycle_v1` / `random_v2` for older full-universe stores. The wrapper
resolves this lineage and its required profile
before sourcing `jobs/env.sh`; there is no cross-environment runtime fallback.
A root override never selects a lineage implicitly. CosyVoice concurrency submits scalar upstream requests in parallel
so vLLM can dynamically batch the LLM stage; Flow/HiFT decoding remains
per-request. Source and target are two separate concurrent phases. When
`--batch-size` is omitted, it follows `--max-concurrency`; explicit batch size
still wins. On a dedicated RTX 4090 D, use `--max-concurrency 4` for both
CosyVoice2 and CosyVoice3; concurrency 8 regressed despite ample memory. Re-run
the sweep before carrying this value to a different GPU or runtime. Measurements
and boundaries are recorded in
[`014-wmt19-cosyvoice-vllm-concurrency.md`](../docs/experiments/results/014-wmt19-cosyvoice-vllm-concurrency.md)
remains historical only.
Both Qwen-specific wrappers reject a caller-supplied `--provider`; use the
provider-neutral wrappers when provider selection is required.

Translation-speech tokenizer views are separate canonical siblings of each
branch's waveform store. The Qwen launcher follows both physical speech branches
through one long-lived tokenizer provider while preserving independent stores,
producer locks, and resume watermarks. It does not add a speech-quality gate;
the Qwen speech stores already inherit the generated-translation selection:

```bash
jobs/wmt19/translation/speech/tokenize.sh zh-en longcat \
  --provider moss --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec \
  --device cuda:0 --batch-size 24
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh glm4 \
  --device cuda:1 --batch-size 16
```

The multi-branch follower visits each branch in bounded `--branch-samples`
quanta, so an older backlog in one direction cannot starve the other. Multiple
visible devices create independent full-model provider replicas; this is data
parallel materialization, not DDP.

The wrappers above are producer launchers. Use the real CLI for a read-only
coverage check, for example
`python -m scripts.wmt19.translation_speech_tokenizer status --branch zh-en
--provider qwen --tokenizer bicodec`. The views share the same
translation-speech input identity and can be opened independently through
`translation_speech(...).tokenize("bicodec").open()` and
`translation_speech(...).tokenize("glm4").open()`. Training should reopen this
fixed committed snapshot at each epoch boundary. Consumers that must observe
new commits within one long-lived reader use `open_live()`; `load()` remains a
compatibility alias for `open()`.

## Cost production and store maintenance

WMT19 and Common Voice cost-aware producers consume independently published
read-only plans. Generate them first with `jobs/wmt19/translation/costs.sh` or
`jobs/common_voice/tokenizer/costs.sh`; use the same resource parameters as the
materializer. The producer accepts `--costs-file` for an explicit plan.

Permission, paired-feature recovery and staging quarantine wrappers now call
`scripts.anydataset_store.maintenance`. Ownership uses explicit `--uid`/`--gid`;
locks are retained, feature recovery preserves payloads, and staging cleanup
quarantines a sealed store's staging. Full commands and compatibility changes
are documented in [the repository refactor record](../docs/refactor/repository.md).
