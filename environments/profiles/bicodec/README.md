# BiCodec

Production capability for publishing BiCodec tokenizer views. It uses the shared
`torch_cuda129` runtime with Torch 2.9.1, Transformers 4.57.3 and AnyTrain's
`bicodec` extra, including the pinned Spark-TTS fork. The same verified prefix
also supports the `s2s_bicodec` training capability.

```bash
environments/profiles/bicodec/install.sh /absolute/path/to/python
```
