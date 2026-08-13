# CosyVoice vLLM

Production CosyVoice 2/3 producer using the verified upstream commit
`074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`. Clone it recursively, set
`COSYVOICE_SOURCE_ROOT`, then run this profile. The checkout stays importable via
the installed environment's `.pth` entry; its Matcha-TTS submodule is part of the
source contract and is pinned at `dd9105b34bf2be2230f4aa1e4769fb586a3c824e`.
The verifier checks both the parent gitlink and the checked-out submodule HEAD.
The installer filters the upstream requirements file's older
Torch/Transformers/ONNX pins and installs the profile pins instead.

```bash
COSYVOICE_SOURCE_ROOT=/path/to/CosyVoice \
  environments/profiles/cosyvoice_vllm/install.sh /absolute/path/to/python
```
