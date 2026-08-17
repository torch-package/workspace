# MOSS-TTS PyTorch

Production MOSS-TTS v1.5 producer using the verified Python 3.12, Torch 2.9.1,
CUDA 12.9 and Transformers 5.0 closure. Model and codec snapshots remain pinned
by Workspace artifacts; they are not downloaded by the installer. TorchCodec's
native runtime pins `ffmpeg==6.1.1`; the target Python must therefore belong to
a Conda-managed prefix.

```bash
environments/profiles/moss_torch/install.sh /absolute/path/to/python
```
