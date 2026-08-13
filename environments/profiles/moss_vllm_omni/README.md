# MOSS-TTS vLLM-Omni Probe

Probe-only MOSS-TTS vLLM-Omni closure. Installation requires
`--allow-probe`. The runtime is not production-ready: the current MOSS Audio
Tokenizer mapping loads 1600 of 1606 weights. A successful install and
`pip check` do not override that model-level blocker.

```bash
environments/profiles/moss_vllm_omni/install.sh \
  /absolute/path/to/python --allow-probe
```
