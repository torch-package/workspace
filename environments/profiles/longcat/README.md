# LongCat

Production producer profile for the pinned LongCat Audio Codec integration.
AnyTrain's `longcat` extra owns the upstream source commit. This is a full
Workspace capability on the shared `torch_cuda129` runtime and can publish
static codec views for training consumers.
Opus decoding pins native `ffmpeg==6.1.1` and pip-installed
`torchcodec>=0.8,<0.9`. The target Python must belong to a Conda-managed prefix;
before pip, the installer selects Conda from `WORKSPACE_CONDA_EXE`, then
`CONDA_EXE`, then `PATH`, and installs FFmpeg into that prefix.

```bash
environments/profiles/longcat/install.sh /absolute/path/to/python
```
