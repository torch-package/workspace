# Reproducible Environments

`environments/default.yaml` is the dependency source of truth. A runtime is one
installable dependency closure: it owns Python/CUDA and package constraints,
native Conda requirements, AnyTrain extras and contracts, source trees, installer,
and verifier. A profile is a workload capability with its own support status,
consumer scope, and pinned external assets. Several profiles may reference one
runtime and use the same verified prefix.

`environments/_locations/<location>.yaml` optionally overrides that shared default
per location. Its `runtimes` and `profiles` are tables keyed by entry id; each
entry merges field-by-field onto the same-id default entry, so a location pin
changes only the fields it names. List-valued fields (`requirements`,
`conda_requirements`, `no_build_isolation_requirements`, `anytrain_extras`,
`anytrain_contracts`, `source_trees`, `external_sources`) replace the default list
entirely instead of concatenating. An id that is absent from `default.yaml` adds a
location-only entry and must then supply every required field, so location-specific
pins live in the location file and not in the shared default. `LOCATION` selects the
overlay (`fudan` by default) as well as where the prefix is installed and activated;
every registry loader also accepts an explicit `location=` override. The registry
validates the merged result, so an invalid overlay fails like an invalid default.

Resolved profiles derive `incompatible` from differing runtime IDs. Profiles
that reference the same runtime are compatible capabilities of the same prefix;
genuinely conflicting closures remain separate runtimes.

## Profiles

| ID | Status | Scope | Runtime | Boundary |
| --- | --- | --- | --- | --- |
| `bicodec` | production | producer | `torch_cuda129` | BiCodec tokenizer views |
| `dac` | production | producer | `dac_cuda129` | DAC 44.1 kHz / 8 kbps tokenizer views; checkpoint must be pre-populated |
| `dac_training` | production | training | `dac_cuda129` | DAC representation training with Hydra and AnyTrain flow support |
| `s2s_bicodec` | production | training | `torch_cuda129` | Qwen3 S2S training over materialized GLM4/BiCodec codes |
| `longcat` | production | producer | `torch_cuda129` | LongCat codec view production |
| `glm4` | production | producer | `glm4_cuda124` | GLM-4 tokenizer producer; pinned Transformers 4.44.1 source |
| `qwen_translation` | production | producer | `torch_cuda129` | Qwen3 WMT19 translation generation; Accelerate 1.12.0 |
| `translation_quality` | production | producer | `translation_quality_cuda129` | WMT19 model-v2 decisions with Bicleaner, NumPy 1.x and TensorFlow 2.20 |
| `qwen_torch` | production | producer | `torch_cuda129` | Qwen3-TTS PyTorch, FlashAttention 2.8.3, Transformers 4.57.3 |
| `moss_torch` | production | producer | `moss_torch_cuda129` | MOSS-TTS PyTorch, Transformers 5.0.0 |
| `s2s_qwen35` | probe | training | `qwen35_cuda129` | Qwen3.5 S2S training; Transformers 5.23.0, Liger, Flash-Linear-Attention and causal-conv1d; pending GPU verification |
| `cosyvoice_vllm` | legacy | producer | `cosyvoice_vllm_cuda128` | retired; environment removed 2026-08-22 |
| `vllm_omni` | production | producer | `vllm_omni_cuda130` | Qwen3-TTS through vLLM-Omni 0.26 |
| `moss_vllm_omni` | probe | producer | `vllm_omni_cuda130` | runtime-compatible; blocked on 1600/1606 codec weights |
| `speech_quality` | production | sidecar | `torch_cuda129` | pinned Whisper and UTMOS audit job |
| `stable_codec` | legacy | sidecar | `stable_codec_cuda121` | Python 3.9 historical closure only |

Versions follow “newest compatible and verified”, not newest distribution in
isolation. For example, Qwen3-TTS fixes Transformers 4.57.3 and Accelerate 1.12.0,
MOSS fixes Transformers 5.0.0, and vLLM-Omni owns the newer Transformers 5.15 /
Torch 2.11 closure. Speech-to-speech Qwen3.5 needs a 5.x Transformers, which the
Qwen-TTS pin of the shared prefix rules out, so it keeps its own `qwen35_cuda129`
runtime. Bicleaner requires NumPy below 2 while Spark-TTS requires
NumPy 2.2.3 or newer, so translation quality remains a separate runtime. DAC's
latest AudioTools dependency requires Protobuf below 3.20 while Qwen-TTS's ONNX
Runtime requires Protobuf 4.25.8 or newer, so DAC is also isolated. TaDiCodec
also remains separate because it pins the older Python 3.10 / Torch 2.8 /
Transformers 4.42 / FlashAttention 2.7 closure. These hard boundaries are why
several runtimes remain.

`workspace` runtimes install the local projects in dependency order:
AnyDataset, AnyTrain with every extra declared by the runtime, Workspace, and the optional
consumer. Sidecars install AnyTrain plus the selected extra but not packages
whose Python or dependency constraints conflict with the sidecar.

`glm4` and `speech_quality` are `workspace` runtimes even though their scopes
are tokenizer production and quality evaluation: their launchers import Workspace
jobs and therefore require the complete Workspace runtime.

## Install

Create an empty environment with the Python minor listed by the profile's
runtime, then pass its Python executable explicitly. Installing any profile
installs its complete runtime, including the other compatible capabilities:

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
Every runtime that installs TorchCodec also installs `ffmpeg==6.1.1` this way
so the TorchCodec runtime has its required native libraries. CUDA 12.9 profiles
currently use TorchCodec 0.8, while the Torch 2.11 vLLM-Omni profiles use
TorchCodec 0.15.

The common layer reads complete Torch/TorchAudio/TorchCodec/Transformers
requirements and the CUDA wheel index from the registry, upgrades build tooling,
installs Torch/TorchAudio from that CUDA index and TorchCodec/Transformers from
the normal package index, then exports the full registry package set as
`PIP_CONSTRAINT`.
That constraint remains active for runtime-specific dependencies, AnyTrain extras,
Workspace and an optional consumer, so a conflicting dependency fails during
resolution instead of mutating the environment before verification. It then installs
the local project chain. It finishes with `pip check`, every runtime-declared
AnyTrain contract, the runtime verifier, and
`<sys.prefix>/.workspace-environment.json`. It is fail-fast and can be rerun on
the same prefix. The normal editable-install path resolves dependencies; the
opt-in `WORKSPACE_INSTALL_PROJECTS_AS_WHEELS=1` path deliberately builds and
installs local wheels without re-solving their already constrained dependencies.

GitHub source dependencies use archives for exact commit hashes with SHA-256
verification. Workspace and AnyTrain declare the same direct references so pip
resolves one source identity while retaining HTTP retry and wheel caching.

When a job sets `WORKSPACE_PROFILE_ID`, `jobs/env.sh` invokes the activation
validator with the active Python. A schema 2 manifest identifies the runtime,
lists all profiles it supports, carries the runtime kind, and records the same
resolved Python executable. `jobs/env.sh` may switch between listed profiles in
one initialized shell, but rejects a profile from another runtime. Schema 1
single-profile manifests remain accepted for already published prefixes.

At Fudan, a profile-bound wrapper resolves the active prefix before Conda activation
through the location-owned `envs/by-profile/<id>` symlink. The symlink targets the
exact Conda or venv prefix, not its family directory. Publishing this deployment
index is a separate maintenance step after installation and verification. Multiple
`by-profile` links may target one verified runtime prefix; the index does not alter
registry dependencies.

Workspace installs base `anydataset`, `datasets` without its `audio` extra, and
`huggingface-hub`. Audio decoding remains on Workspace/AnyDataset's explicit AV
and TorchAudio paths; the Hugging Face dependency must not introduce TorchCodec
or replace a profile's Torch family.

The CUDA wheels default to the matching official PyTorch index. Set
`WORKSPACE_TORCH_INDEX_URL` only to an equivalent mirror carrying the same
build tags. Profiles requiring a source checkout also require:

- `GLM4_VOICE_SOURCE_ROOT`, pinned at
  `eb00ce9142e8d98b0ed7c57cd47e0d6d5dce9a1a`;

The retired `cosyvoice_vllm` profile retains its historical source-tree
contract in the registry but has no supported installer.

The verifier checks those Git revisions as well as distribution versions,
Torch's CUDA runtime, AnyTrain's public TTS contract and `pip check`.

Probe profiles require `--allow-probe`. This authorizes installation for
diagnosis; it does not change their support status. Legacy profiles always
fail the common installer and retain only their historical README/runbook.

Installation never belongs in `jobs/`: job wrappers activate a profile that
was already installed and verified.
