# Speech Quality

Production Workspace runtime for pinned Whisper and UTMOS evaluation. AnyTrain's
`speech` extra installs `openai-whisper==20250625`; the evaluator validates the
UTMOS repository commit and weights digest when it loads the model. The complete
Workspace runtime is installed because the audit is launched through a Workspace
job.

```bash
environments/profiles/speech_quality/install.sh /absolute/path/to/python
```
