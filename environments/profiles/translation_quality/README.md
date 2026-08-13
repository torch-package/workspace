# Translation Quality

This profile runs the WMT19 model-v2 decision producer. It pins the validated
Bicleaner AI, TensorFlow, legacy Keras and Transformers closure and installs the
complete Workspace job runtime.

```bash
environments/profiles/translation_quality/install.sh /absolute/path/to/python
```

Set `TF_USE_LEGACY_KERAS=1` before launching the model-v2 job, as documented in
`docs/fdu-remote.md`.
