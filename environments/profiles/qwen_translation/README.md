# Qwen Translation

This profile runs the pinned Qwen3-0.6B WMT19 translation producer. It installs
the Workspace job runtime and AnyTrain's translation backend with the verified
shared Torch 2.9.1 / Transformers 4.57 closure. The profile also pins Accelerate 1.12.0,
which Transformers requires when the translation backend supplies a device map.

```bash
environments/profiles/qwen_translation/install.sh /absolute/path/to/python
```
