# Reproducible Environments

`environments.toml` is the dependency source of truth. It lists each isolated
dependency closure, its support status, consumer scope, Python/CUDA/Torch/
TorchAudio/TorchCodec/Transformers constraints, additional distribution
requirements, exact native Conda requirements, AnyTrain extras, pinned external
sources, conflicts, installer and verifier. `LOCATION` never changes these
versions; it only selects where an environment is installed and activated.

`incompatible` records symmetric, explicitly forbidden profile pairs. It is not
an invitation to merge unlisted profiles: each profile remains an isolated
dependency closure unless a combined profile is separately registered and verified.

## Profiles

| ID | Status | Scope | Runtime | Boundary |
| --- | --- | --- | --- | --- |
| `bicodec` | production | producer | workspace | BiCodec tokenizer views; separate from GLM-4 and S2S training |
| `s2s_bicodec` | production | training | workspace | Qwen3 S2S training over materialized GLM4/BiCodec codes |
| `longcat` | production | producer | workspace | LongCat codec view production |
| `glm4` | production | producer | workspace | GLM-4 tokenizer producer; pinned Transformers 4.44.1 source |
| `qwen_translation` | production | producer | workspace | Qwen3 WMT19 translation generation; Accelerate 1.12.0 |
| `translation_quality` | production | producer | workspace | WMT19 model-v2 decisions with Bicleaner |
| `qwen_torch` | production | producer | workspace | Qwen3-TTS PyTorch, FlashAttention 2.8.3, Transformers 4.57.3 |
| `moss_torch` | production | producer | workspace | MOSS-TTS PyTorch, Transformers 5.0.0 |
| `cosyvoice_vllm` | production | producer | workspace | CosyVoice embedded vLLM 0.11 |
| `vllm_omni` | production | producer | workspace | Qwen3-TTS through vLLM-Omni 0.26 |
| `moss_vllm_omni` | probe | producer | workspace | blocked on 1600/1606 codec weights |
| `speech_quality` | production | sidecar | workspace | pinned Whisper and UTMOS audit job |
| `stable_codec` | legacy | sidecar | sidecar | Python 3.9 historical closure only |

`workspace` runtimes install the local projects in dependency order:
AnyDataset, AnyTrain with the selected extras, Workspace, and the optional
consumer. Sidecars install AnyTrain plus the selected extra but not packages
whose Python or dependency constraints conflict with the sidecar.

`glm4` and `speech_quality` are `workspace` runtimes even though their scopes
are tokenizer production and quality evaluation: their launchers import Workspace
jobs and therefore require the complete Workspace runtime.

## Install

Create an empty environment with the Python minor listed by the profile, then
pass its Python executable explicitly:

```bash
environments/profiles/qwen_torch/install.sh /absolute/env/bin/python
```

For a full training consumer, set its project root before installation:

```bash
WORKSPACE_PROFILE_CONSUMER=/path/to/speech-to-speech \
  environments/profiles/s2s_bicodec/install.sh /absolute/env/bin/python
```

When a profile declares `conda_requirements`, the target Python must belong to a
Conda-managed prefix containing `conda-meta`. Before running pip, the common
installer installs those exact native package versions into that prefix. It uses
`WORKSPACE_CONDA_EXE` when set, otherwise `CONDA_EXE`, then `conda` from `PATH`.
Every profile that installs TorchCodec also installs `ffmpeg==6.1.1` this way
so the TorchCodec runtime has its required native libraries. CUDA 12.9 profiles
currently use TorchCodec 0.8, while the Torch 2.11 vLLM-Omni profiles use
TorchCodec 0.15.

The common layer reads complete Torch/TorchAudio/TorchCodec/Transformers
requirements and the CUDA wheel index from the registry, upgrades build tooling,
installs Torch/TorchAudio from that CUDA index and TorchCodec/Transformers from
the normal package index, then exports the full registry package set as
`PIP_CONSTRAINT`.
That constraint remains active for profile-specific dependencies, AnyTrain extras,
Workspace and an optional consumer, so a conflicting dependency fails during
resolution instead of mutating the environment before verification. It then installs
the local project chain. It finishes with `pip check`, the profile verifier and
`<sys.prefix>/.workspace-environment.json`. It is fail-fast and can be rerun on
the same prefix. It never uses `--no-deps`.

When a job sets `WORKSPACE_PROFILE_ID`, `jobs/env.sh` invokes the activation
validator with the active Python. The manifest must identify exactly that profile,
carry its registered `status` and `kind`, and record the same resolved Python
executable. A missing or mismatched manifest is an error, not an invitation to
install or patch dependencies from a job wrapper.

At Fudan, a profile-bound wrapper resolves the active prefix before Conda activation
through the location-owned `envs/by-profile/<id>` symlink. The symlink targets the
exact Conda or venv prefix, not its family directory. Publishing this deployment
index is a separate maintenance step after installation and verification; it does
not alter registry dependencies.

Workspace installs base `anydataset`, `datasets` without its `audio` extra, and
`huggingface-hub`. Audio decoding remains on Workspace/AnyDataset's explicit AV
and TorchAudio paths; the Hugging Face dependency must not introduce TorchCodec
or replace a profile's Torch family.

The CUDA wheels default to the matching official PyTorch index. Set
`WORKSPACE_TORCH_INDEX_URL` only to an equivalent mirror carrying the same
build tags. Profiles requiring a source checkout also require:

- `GLM4_VOICE_SOURCE_ROOT`, pinned at
  `eb00ce9142e8d98b0ed7c57cd47e0d6d5dce9a1a`;
- `COSYVOICE_SOURCE_ROOT`, recursively pinned at
  `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`, with Matcha-TTS pinned at
  `dd9105b34bf2be2230f4aa1e4769fb586a3c824e`.

The verifier checks those Git revisions as well as distribution versions,
Torch's CUDA runtime, AnyTrain's public TTS contract and `pip check`.

Probe profiles require `--allow-probe`. This authorizes installation for
diagnosis; it does not change their support status. Legacy profiles always
fail the common installer and retain only their historical README/runbook.

Installation never belongs in `jobs/`: job wrappers activate a profile that
was already installed and verified.
