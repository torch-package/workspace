# BiCodec

Production runtime for publishing and consuming BiCodec views. The profile
pins the verified Torch 2.5 / CUDA 12.4 line and installs AnyTrain's `bicodec`
extra, including the pinned Spark-TTS fork. Do not combine it with the GLM-4
producer: GLM-4 requires Transformers 4.44.1, below the BiCodec constraints.

```bash
environments/profiles/bicodec/install.sh /absolute/path/to/python
```
