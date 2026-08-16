# Speech Quality

Production Workspace runtime for pinned Whisper and UTMOS evaluation. AnyTrain's
`speech` extra installs `openai-whisper==20250625`; the evaluator validates the
UTMOS repository commit and weights digest when it loads the model. The complete
Workspace runtime is installed because the audit is launched through a Workspace
job. This profile shares `torch_cuda129` with the compatible producer and training
capabilities. Torchaudio 2.9.1 delegates Opus waveform decoding to the pinned
`torchcodec>=0.8,<0.9`, whose native runtime pins `ffmpeg==6.1.1`. The target
Python must belong to a Conda-managed prefix; before pip, the installer selects Conda from
`WORKSPACE_CONDA_EXE`, then `CONDA_EXE`, then `PATH`, and installs FFmpeg into
that prefix.

```bash
environments/profiles/speech_quality/install.sh /absolute/path/to/python
```
