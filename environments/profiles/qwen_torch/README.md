# Qwen3-TTS PyTorch

Production Qwen3-TTS producer. AnyTrain's `qwen-tts` extra installs the pinned
Qwen source as distribution `qwen-tts==0.1.1`; Transformers stays at 4.57.3.
The pinned Workspace provider uses FlashAttention2, so this profile also installs
`flash-attn==2.8.3` after Torch with build isolation disabled. This closure cannot
contain vLLM or vLLM-Omni 0.26.

```bash
environments/profiles/qwen_torch/install.sh /absolute/path/to/python
```
