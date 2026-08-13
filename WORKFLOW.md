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
| Generate paired speech | `cosyvoice_vllm` for the default CosyVoice path, `qwen_torch` for the retained Qwen path | `jobs/wmt19/translation/speech/produce.sh {zh-en|en-zh}` | committed translations | branch waveform store | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Audit speech quality | `speech_quality` | `jobs/wmt19/translation/speech/audit.sh audit` | configured provider's complete model-v2-selected waveform universe | reusable speech-quality decisions and report | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Produce codec tokens | `longcat`, `bicodec`, or `glm4` | `jobs/wmt19/translation/speech/tokenize.sh {zh-en|en-zh} TOKENIZER` | complete branch waveform store | complete tokenizer sibling store; model-v2 ∩ speech-quality `accept` reader | `STATIC_HOME` read/write; `DYNAMIC_HOME` read/write |
| Consume published views | consumer profile | consumer-owned read-only entry | published stores and model artifacts | consumer-owned outputs | `STATIC_HOME` read-only; `DYNAMIC_HOME` read/write |

Translation generation and the model-v2 filter can run incrementally as fragments
commit. The translation selection is a reader view and does not change the
universe used by the later speech producer.

The audit reconstructs the same provider-specific speech resource as the speech
producer and tokenizer jobs. It defaults to `cosyvoice3`; provider identity
arguments such as `--provider`, CosyVoice reference identity and `--load-vllm`,
or Qwen `--qwen-lineage` must match the waveform producer. Speech-quality
decisions are bound to that complete waveform universe after the translation
model-v2 selection. `--samples` is the decision-prefix target used for readiness
and report summarization; it is not part of the decision input identity. Physical
production advances in stable windows of up to 1,000 rows, so an invocation may
publish past that target and later invocations reuse the same growing selection.
Tokenizer reads use the intersection of
the model-v2 selection and the reusable speech-quality `accept` decisions. The
tokenizer producer still follows the complete physical waveform prefix, including
rows that the reader will later reject. This deliberate extra work keeps physical
coverage complete and resumable. The waveform and tokenizer physical identities do
not change when the read-time selection is applied. The consumer-visible read chain
is `translations().direction(...).synthesize(PROVIDER).quality().tokenize(...)`;
physical waveform and tokenizer production remains complete.

## Activation

Install the selected profile once with
`environments/profiles/<id>/install.sh`. The installer writes
`<sys.prefix>/.workspace-environment.json` after verification. A profile-bound
workflow wrapper selects its required `WORKSPACE_PROFILE_ID`; the caller selects
the matching installed runtime through `WORKSPACE_PYTHON` or the activated Conda
environment:

```bash
WORKSPACE_PYTHON=/absolute/env/bin/python \
WORKSPACE_SKIP_CONDA_ACTIVATE=1 \
jobs/wmt19/translation/qwen3.sh zh-en --device cuda:0
```

`jobs/env.sh` validates the wrapper-selected profile before a job runs. It fails
if the profile is unknown, the manifest is missing or malformed, its
profile/status/kind differs, or the recorded Python executable is not active. A
caller may pre-set `WORKSPACE_PROFILE_ID` only to the same value; a conflict fails
before activation. `LOCATION` selects physical roots; it cannot substitute a
dependency closure. A wrapper must not call `pip install` or bypass this check.
