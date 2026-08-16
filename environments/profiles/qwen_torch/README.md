# Qwen3-TTS PyTorch

Production Qwen3-TTS producer. AnyTrain's `qwen-tts` extra installs the pinned
Qwen source as distribution `qwen-tts==0.1.1`; Transformers stays at 4.57.3.
The pinned Workspace provider uses FlashAttention2, so this profile also installs
`flash-attn==2.8.3` after Torch with build isolation disabled. It shares the
`torch_cuda129` prefix with translation, codec, speech-quality and S2S
capabilities. Translation quality remains separate because Bicleaner requires
NumPy below 2 while Spark-TTS requires NumPy 2.2.3 or newer; vLLM-Omni remains
separate because its Transformers 5 closure is incompatible.

```bash
environments/profiles/qwen_torch/install.sh /absolute/path/to/python
```
