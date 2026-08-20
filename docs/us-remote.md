# US remote environment contract

US jobs use the shared `/share5_video` mount. `jobs/env.sh` detects this
location through `/share5_video`, selects `LOCATION=us`, and defaults to the
verified shared `torch_cuda129` prefix:

```text
/share5_video/users/yin.zhu/envs/py312-cu129-torch/conda
```

Profile-bound jobs should publish a direct symlink for each profile under:

```text
/share5_video/users/yin.zhu/envs/by-profile/<profile-id>
```

The root can be overridden for a maintenance or migration task with
`US_WORKSPACE_ENV_ROOT`. The target must be exactly one verified Conda prefix
(`conda-meta/`) or venv prefix (`pyvenv.cfg`) and must contain the matching
`.workspace-environment.json` manifest. `jobs/env.sh` fails before activation
when the entry is missing, malformed, or points to a different runtime kind.

The profiles used by current US jobs are:

| Profile | Expected US runtime family | Main consumers |
| --- | --- | --- |
| `speech_quality` | `py312-cu129-torch` | Common Voice and WMT19 speech-quality audit |
| `translation_quality` | `py312-cu129-translation-quality` | WMT19 model-v2 filter |
| `qwen_translation` | `py312-cu129-torch` | WMT19 Qwen translation |
| `vllm_omni` | `py312-cu130-vllm-omni` (or the explicitly verified `-clean` variant) | Qwen Omni speech production and benchmark |
| `longcat` | `py312-cu129-torch` | Common Voice LongCat tokenizer |
| `qwen_torch` | `py312-cu129-torch` | Qwen PyTorch TTS and speaker-grid jobs |
| `bicodec` | `py312-cu129-torch` | BiCodec speaker-grid jobs |
| `glm4` | `py312-cu124-glm4` | GLM4 speaker-grid jobs |
| `moss_torch` | `py312-cu129-moss-tts` | MOSS-TTS waveform/provider jobs |
| `tadicodec` | `py310-cu128-tadicodec` | TaDiCodec tokenizer/TTS inference and smoke jobs |

The family names are deployment labels, not a second source of truth for
dependencies. `environments/environments.toml` and the matching installer and
verifier define the required Python, CUDA, Torch, codec, and project packages.

The US `torch_cuda129` rebuild is intentionally driven through the
`qwen_translation` profile: the registry resolves that profile to the shared
runtime and publishes all compatible profile links after verification. The
builder's `/share5_video/users/yin.zhu/envs/py312/bin/python` is only a base
interpreter for creating the new prefix; jobs must use the published prefix or
profile index.

The `tadicodec` runtime also verifies `TADICODEC_SOURCE_ROOT` against the
pinned TaDiCodec checkout revision before publishing its profile index.
