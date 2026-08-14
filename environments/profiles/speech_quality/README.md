# Speech Quality

Production Workspace runtime for pinned Whisper and UTMOS evaluation. AnyTrain's
`speech` extra installs `openai-whisper==20250625`; the evaluator validates the
UTMOS repository commit and weights digest when it loads the model. The complete
Workspace runtime is installed because the audit is launched through a Workspace
job. TorchCodec 0.8 is part of this profile because Torchaudio 2.9 delegates Opus
waveform decoding to it.

```bash
environments/profiles/speech_quality/install.sh /absolute/path/to/python
```
