# Workflow

This document is the execution contract for the WMT19 translation-to-speech
pipeline. Package versions and profile installation remain defined by
[`environments/environments.toml`](environments/environments.toml); jobs never
install dependencies.

## Current Mainline

The canonical production path is Qwen `cycle_v3`:

```text
raw WMT19
  -> Qwen3 generated translation
  -> model-v2 translation accept decisions
  -> Qwen cycle_v3 paired waveform with vLLM-Omni
  -> speech-quality decisions
  -> full-universe tokenizer views
  -> .quality("generated") read-time projection
```

Run each direction independently through translation, translation quality, and
waveform production. Speech-quality production must name the same Qwen resource
explicitly because the provider-neutral audit CLI also supports other providers.
The following commands identify independent jobs; `follow` and tokenizer production
may remain live while their upstream stores grow:

```bash
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
jobs/wmt19/translation/filter/model_v2.sh produce --branch zh-en --device cuda:0
jobs/wmt19/qwen_tts/translation_speech.sh zh-en --device cuda:0
jobs/wmt19/translation/speech/audit.sh follow --branch zh-en \
  --provider qwen --qwen-lineage cycle_v3 --device cuda:0
jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh bicodec --device cuda:0
```

`cycle_v2` is an explicit PyTorch rollback. `cycle_v1` and `random_v2` are
historical full-universe lineages. A root override changes storage only and never
selects one of these lineages.

## Storage And Permissions

`STATIC_HOME` is the canonical, publishable store. A producer needs read/write
access to commit a new source, decision, waveform, or tokenizer view; a downstream
reader needs read-only access. `DYNAMIC_HOME` is for staging, logs, debug output,
and recoverable intermediate state, and both producers and readers need read/write
access. It is not a canonical dataset location.

Model downloads use `HF_HOME`/`HF_HUB_CACHE` or `TORCH_HOME`, derived from the
active `WORKSPACE_ENV_HOME` under `DYNAMIC_HOME` unless explicitly overridden.
A cache snapshot is neither a published model artifact nor a dataset store.
Published immutable model artifacts live under `MODELS_HOME` (default
`$STATIC_HOME/models`) and require their `.workspace-model.json` manifest.

| Stage | Profile | Job | Canonical input | Canonical output | Required access |
| --- | --- | --- | --- | --- | --- |
| Generate translation | `qwen_translation` | `jobs/wmt19/translation/qwen3.sh {zh-en|en-zh}` | raw WMT19 | growing `translations()` branches | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Decide translation quality | `translation_quality` | `jobs/wmt19/translation/filter/model_v2.sh produce` | committed translation fragments | growing model-v2 decision view | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Generate Qwen paired speech | `vllm_omni` | `jobs/wmt19/qwen_tts/translation_speech.sh {zh-en|en-zh}` | model-v2 `accept` generated translations | Qwen `cycle_v3` selected-input waveform store | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Generate native validation speech | `vllm_omni` | `jobs/wmt19/qwen_tts/source_validation_speech.sh` | WMT19 `validation` source/target pairs | `speech/qwen/waveform/validation` | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Produce speech-quality decisions | `speech_quality` | `jobs/wmt19/translation/speech/audit.sh follow --provider qwen --qwen-lineage cycle_v3` | growing Qwen `cycle_v3` waveform universe | reusable speech-quality decisions and follower report | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Produce codec tokens | `longcat`, `bicodec`, `dac`, or `glm4` | `jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh TOKENIZER` | both Qwen `cycle_v3` waveform branches | shared full-universe tokenizer stores | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Consume published views | consumer profile | consumer-owned read-only entry | published stores and model artifacts | consumer-owned outputs | `STATIC_HOME` read-only; `DYNAMIC_HOME` read/write |

Translation generation and the model-v2 filter can run incrementally as fragments
commit. New speech resources pass the fixed committed `accept` selection as the
materializer `dataset_factory`; rejected rows are never sent to TTS. The existing
model-v2 decision binding keeps `input_id=None`, so running decision caches do not
move. A separately computed selection identity enters the downstream speech input ID.

The provider-neutral speech-quality CLI reconstructs the same provider-specific
speech resource as the speech producer and tokenizer jobs. Its generic default remains
`cosyvoice3`, so the Qwen mainline always passes
`--provider qwen --qwen-lineage cycle_v3`. Provider identity arguments must match
the waveform producer. Speech-quality
decisions use the reusable `generated` profile and bind directly to that physical waveform
universe. `quality("generated")` does
not add or change translation filtering. `follow` waits for newly committed waveform
segments until the source is sealed; `--once` or `--max-new-samples` gives it an
explicit bounded policy. `audit --samples N` ensures and summarizes a fixed prefix,
while `status --samples N` is read-only. The sample budget is not part of decision
identity. Physical production advances in stable windows of up to 1,000 rows, so
later invocations reuse the same growing selection.
Tokenizer production always follows the configured provider's complete physical
waveform universe. Speech-quality and any later filter remain parallel decision
views: `.quality("generated").tokenize(...)` opens the same tokenizer path and input identity,
then `selection_factory` projects accepted rows by stable `sample_id`. Distinct
filter policies therefore reuse one codec store without copying or recomputing it.
The mainline chain is
`translations().direction(...).synthesize("qwen").quality("generated").tokenize(...)`.
Provider-neutral `jobs/wmt19/translation/speech/{produce,tokenize}.sh` wrappers
remain available for explicit CosyVoice, MOSS, or Spark workflows, but they do not
define the Qwen production default.

## Activation

Install the selected profile once with
`environments/profiles/<id>/install.sh`. The installer writes
`<sys.prefix>/.workspace-environment.json` after verifying the profile's complete
runtime. The manifest lists every compatible profile served by that prefix. A profile-bound
workflow wrapper selects its required `WORKSPACE_PROFILE_ID`. At Fudan,
`jobs/env.sh` resolves the matching installed runtime from the location-owned
`envs/by-profile/<id>` symlink before Conda activation. An explicit runtime remains
available for maintenance or a profile whose index has not been published:

```bash
WORKSPACE_PYTHON=/absolute/env/bin/python \
WORKSPACE_SKIP_CONDA_ACTIVATE=1 \
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
```

`jobs/env.sh` validates the wrapper-selected profile before a job runs. It fails
if the profile is unknown, the manifest is missing or malformed, its runtime/kind
differs, the profile is not listed, or the recorded Python executable is not
active. Re-sourcing may select another listed profile from the same runtime;
switching to a different runtime fails before activation. `LOCATION` selects
physical roots; it cannot substitute a dependency closure. A wrapper must not
call `pip install` or bypass this check.
