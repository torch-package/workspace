# Speech-to-Speech Qwen3.5

Training runtime for the speech-to-speech Qwen3.5 backbone. It uses Torch
2.9.1 / CUDA 12.9, Transformers 5.23.0, Liger Kernel 0.8.5, FlashAttention
2.8.3, Flash-Linear-Attention 0.6.0 and causal-conv1d 1.7.0, and includes
Hydra plus the BiCodec, LongCat and GLM4 token contracts. Transformers 5.24
renames `CausalLMOutputWithPast.past_key_values` to `cache`, which the model
and generation code still construct and read, so the runtime stays below it.

It is a separate runtime from `torch_cuda129`: Qwen3.5 needs a 5.x
Transformers while Qwen-TTS fixes 4.57.3 in the shared prefix.

```bash
WORKSPACE_PROFILE_CONSUMER=/path/to/speech-to-speech \
  environments/profiles/s2s_qwen35/install.sh /absolute/path/to/python
```

causal-conv1d builds from source against the target prefix's own Torch and
`cuda-nvcc`; flash-attn comes from its prebuilt wheel, so pass that wheel's
directory through `PIP_FIND_LINKS` to avoid the GitHub release download. Run
the installer on the oldest supported OS so the compiled extension loads on
every host.

On Fudan, `tests/test_qwen35_varlen.py::test_stock_build_packed_matches_per_sample_on_gpu`
in the consumer repository is the live check of this runtime: it packs several
sequences into one padded-free batch and requires the logits and every
gradient to match the samples run one by one through the real fla and
causal-conv1d kernels.
