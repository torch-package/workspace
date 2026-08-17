# Translation Quality

This profile runs the WMT19 model-v2 decision producer. Its isolated
`translation_quality_cuda129` runtime pins the validated Bicleaner AI,
NumPy 1.x, TensorFlow 2.20.0, TF-Keras 2.20.1 and Transformers 4.57.3 closure and
installs the complete Workspace job runtime. It cannot share the Spark-TTS
runtime because Spark-TTS requires NumPy 2.2.3 or newer while Bicleaner 3.6
requires NumPy below 2. Bicleaner 3.6 also requires TensorFlow below 2.21.

```bash
environments/profiles/translation_quality/install.sh /absolute/path/to/python
```

Set `TF_USE_LEGACY_KERAS=1` before launching the model-v2 job, as documented in
`docs/fdu-remote.md`.
