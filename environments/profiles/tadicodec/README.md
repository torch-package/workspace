# TaDiCodec

Isolated sidecar runtime for the TaDiCodec implementation in
`third_party/Diffusion-Speech-Tokenizer`. The closure follows the upstream
installation contract: Python 3.10, Torch/TorchAudio 2.8.0 with CUDA 12.8,
Transformers 4.42.4, and FlashAttention 2.7.4.post1. The upstream EnCodec
dependency is pinned to commit `0e2d0aed29362c8e8f52494baf3e6f99056b214f`.

The installer requires `TADICODEC_SOURCE_ROOT` and writes a `.pth` entry for
that exact checkout. The profile installer also installs the matching CUDA
12.8 compiler into the Conda prefix because the upstream Linux FlashAttention
dependency is built from source.

Install the profile into an existing Conda prefix with:

```bash
TADICODEC_SOURCE_ROOT=/absolute/path/to/Diffusion-Speech-Tokenizer \
  environments/profiles/tadicodec/install.sh /absolute/path/to/python \
  --allow-probe
```

On US, the maintained two-level runtime builder is:

```bash
TADICODEC_SOURCE_ROOT=/share5_video/users/yin.zhu/repos/third_party/Diffusion-Speech-Tokenizer \
  US_RUNTIME_ALLOW_PROBE=1 \
  jobs/maintenance/rebuild_us_runtime.sh tadicodec py310-cu128-tadicodec conda
```
