# Workflow

This document is the execution contract for the WMT19 translation-to-speech
pipeline. Package versions and profile installation remain defined by
[`environments/environments.toml`](environments/environments.toml); jobs never
install dependencies.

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
| Generate paired speech | `cosyvoice_vllm` for CosyVoice, `vllm_omni` for default Qwen `cycle_v3`, `qwen_torch` for explicit legacy Qwen lineages | `jobs/wmt19/translation/speech/produce.sh {zh-en|en-zh}` | model-v2 `accept` generated translations | versioned selected-input branch waveform store | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Generate native validation speech | `vllm_omni` | `jobs/wmt19/qwen_tts/source_validation_speech.sh` | WMT19 `validation` source/target pairs | `speech/qwen/waveform/validation` | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Audit speech quality | `speech_quality` | `jobs/wmt19/translation/speech/audit.sh audit` | configured provider's physical waveform universe | reusable speech-quality decisions and report | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Produce codec tokens | `longcat`, `bicodec`, or `glm4` | `jobs/wmt19/translation/speech/tokenize.sh {zh-en|en-zh} TOKENIZER` | configured provider's physical waveform universe | shared full-universe tokenizer store | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Consume published views | consumer profile | consumer-owned read-only entry | published stores and model artifacts | consumer-owned outputs | `STATIC_HOME` read-only; `DYNAMIC_HOME` read/write |

Translation generation and the model-v2 filter can run incrementally as fragments
commit. New speech resources pass the fixed committed `accept` selection as the
materializer `dataset_factory`; rejected rows are never sent to TTS. The existing
model-v2 decision binding keeps `input_id=None`, so running decision caches do not
move. A separately computed selection identity enters the downstream speech input ID.

The audit reconstructs the same provider-specific speech resource as the speech
producer and tokenizer jobs. It defaults to `cosyvoice3`; provider identity
arguments such as `--provider`, CosyVoice reference identity and `--load-vllm`,
or Qwen `--qwen-lineage` must match the waveform producer. Speech-quality
decisions are bound directly to that physical waveform universe. `quality()` does
not add or change translation filtering. `--samples` is the decision-prefix target used for readiness
and report summarization; it is not part of the decision input identity. Physical
production advances in stable windows of up to 1,000 rows, so an invocation may
publish past that target and later invocations reuse the same growing selection.
Tokenizer production always follows the configured provider's complete physical
waveform universe. Speech-quality and any later filter remain parallel decision
views: `.quality().tokenize(...)` opens the same tokenizer path and input identity,
then `selection_factory` projects accepted rows by stable `sample_id`. Distinct
filter policies therefore reuse one codec store without copying or recomputing it.
The chain is
`translations().direction(...).synthesize(PROVIDER).quality().tokenize(...)`.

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
