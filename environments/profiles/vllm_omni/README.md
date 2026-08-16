# vLLM-Omni

Production vLLM-Omni 0.26 runtime for Qwen3-TTS. It uses a separate process
from the Qwen PyTorch profile because Transformers 5 and 4.57.3 cannot coexist.
The environment's `bin` directory must be first on `PATH` at launch so stage
subprocesses find the matching `ninja` executable. TorchAudio 2.11 decodes
through TorchCodec 0.15, so the profile also pins native `ffmpeg==6.1.1` for
read-side waveform decoding.

```bash
environments/profiles/vllm_omni/install.sh /absolute/path/to/python
```
