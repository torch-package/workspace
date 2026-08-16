# BiCodec

Production runtime for publishing BiCodec tokenizer views. The profile pins the
verified Torch 2.5 / CUDA 12.4 line and installs AnyTrain's `bicodec` extra,
including the pinned Spark-TTS fork. It is not the speech-to-speech training
runtime: that consumer requires Torch 2.8 or newer and uses `s2s_bicodec`.

```bash
environments/profiles/bicodec/install.sh /absolute/path/to/python
```
