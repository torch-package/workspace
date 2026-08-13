# Speech Quality

Production sidecar for pinned Whisper and UTMOS evaluation. AnyTrain's
`speech` extra installs `openai-whisper==20250625`; the evaluator validates the
UTMOS repository commit and weights digest when it loads the model.

```bash
environments/profiles/speech_quality/install.sh /absolute/path/to/python
```
