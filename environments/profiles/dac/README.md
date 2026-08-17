# DAC

Production producer profile for the pinned Descript Audio Codec integration.
It uses the isolated `dac_cuda129` runtime and publishes the default 44.1 kHz /
8 kbps nine-codebook view. The same verified prefix also serves the compatible
`dac_training` profile. The current
`descript-audiotools==0.7.2` release requires `protobuf<3.20`, while Qwen-TTS's
ONNX Runtime requires `protobuf>=4.25.8`, so DAC cannot share `torch_cuda129`.

The pinned upstream checkpoint is
`$ANYTRAIN_HOME/dac/weights_44khz_8kbps_0.0.1.pth`, with SHA-256
`a88eed82a7024ccc1facdb1e605c4c2f99281c8118c22c9895ffa846d8fb61aa`.
The digest was cross-checked against the official release object's Content-MD5.
The producer requires that file to be pre-populated from the verified source. A
missing checkpoint fails explicitly; the workspace profile does not enable the
unsafe download path.

```bash
environments/profiles/dac/install.sh /absolute/path/to/python
```
