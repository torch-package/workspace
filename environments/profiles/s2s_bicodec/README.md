# Speech-to-Speech BiCodec

Production training runtime for the speech-to-speech Qwen3 backbone over
materialized GLM4/BiCodec codes. It uses Torch 2.9.1 / CUDA 12.9, Transformers
4.57.3 and FlashAttention 2.8.3, and includes Hydra plus the BiCodec token
contract. It shares `torch_cuda129` with the `bicodec` tokenizer producer and
the other compatible Workspace workloads.

```bash
environments/profiles/s2s_bicodec/install.sh /absolute/path/to/python
```
