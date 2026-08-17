# Profile Runtime Consolidation

## Outcome

Compatible profiles now share one newest-compatible runtime instead of one
prefix per workflow. Two dependency conflicts remain explicit rather than being
hidden by wrapper-time package changes:

| Runtime | Profiles | Required isolation |
| --- | --- | --- |
| `torch_cuda129` | `bicodec`, `s2s_bicodec`, `longcat`, `qwen_translation`, `qwen_torch`, `speech_quality` | Shared closure |
| `translation_quality_cuda129` | `translation_quality` | Bicleaner requires NumPy `<2`; Spark-TTS requires NumPy `>=2.2.3` |
| `dac_cuda129` | `dac`, `dac_training` | AudioTools requires Protobuf `<3.20`; Qwen-TTS's ONNX Runtime requires Protobuf `>=4.25.8` |

Workspace revision `99137bf` and AnyTrain revision `96ed604` were the deployed
source revisions. All three runtime families and their profile indexes are
published.

## Installed Closures

The shared prefix is
`/mnt/pami201/zhuyin/dynamic/envs/py312-cu129-torch/conda`. Its schema 2
manifest records Python 3.12.13, Torch/TorchAudio 2.9.1+cu129, CUDA 12.9,
TorchCodec 0.8.1, Transformers 4.57.3, NumPy 2.5.2, FlashAttention 2.8.3,
Qwen-TTS 0.1.1, LongCat 0.1.0, Spark-TTS 0.1.0, Accelerate 1.12.0,
Lightning 2.6.5 and PEFT 0.20.0.

The translation-quality prefix is
`/mnt/pami202/zhuyin/dynamic/envs/py312-cu129-translation-quality/conda`.
Its manifest records Bicleaner AI 3.6, NumPy 1.26.4, TensorFlow 2.20.0,
TF-Keras 2.20.1, Torch/TorchAudio 2.9.1+cu129 and Transformers 4.57.3.

The DAC prefix is
`/mnt/pami202/zhuyin/dynamic/envs/py312-cu129-dac/conda`. Its manifest records
both DAC profiles, Descript Audio Codec 1.0.0, Protobuf 3.19.6, TensorBoard
2.20.0, Torch/TorchAudio 2.9.1+cu129, TorchCodec 0.8.1, Transformers 4.57.3,
Hydra 1.3.5 and the AnyTrain flow extra. The fixed 44.1 kHz / 8 kbps checkpoint
has SHA-256
`a88eed82a7024ccc1facdb1e605c4c2f99281c8118c22c9895ffa846d8fb61aa`;
its MD5 also matched the official release object's `Content-MD5` header.

All three prefixes passed `pip check`, the current registry verifier and schema
2 activation on both 144 and 145.

## GPU Validation

The shared runtime passed a real FlashAttention2 bf16 kernel on 144 and 145.
Additional 144 smokes produced these results:

| Path | Result | Peak memory |
| --- | --- | ---: |
| Qwen-TTS | 24 kHz, 59,520-frame WAV; 8.26 s steady request | about 4.6 GB |
| BiCodec | semantic `[99, 1]`, global `[32, 1]` | 1.87 GB |
| LongCat | semantic `[34, 1]`, acoustic `[34, 3]` | 2.92 GB |
| Whisper + UTMOS | VCTK WER 0, CHRF 100, UTMOS 3.895851 | 9.156 GiB reserved |

On 145, the translation-quality runtime loaded the pinned
`wmt19-bicleaner-en-zh` checkpoint on an RTX 4090 D and returned an accept score
of `0.681004`; TensorFlow peak memory was 2.474 GiB. TensorFlow and Torch both
exposed the same GPU.

The DAC candidate loaded the fixed checkpoint on 145, encoded the VCTK sample
to `[1, 177, 9]`, decoded it to `[1, 1, 90624]`, and used 0.879 GiB reserved
memory. Load, encode and decode took 2.42 s, 0.82 s and 0.07 s respectively.

After the generic AnyTrain metadata fix, the Workspace `AudioView.DAC` provider
accepted the upstream `hop_length=np.int64(512)`, reported frame rate
`86.1328125`, and encoded one second of zero audio to `[87, 9]`. The
audio-representation-generator training consumer loaded through the separate
`dac_training` profile, reported the same frame rate, and converted one stream
to `[1, 87, 1024]` features. The combined producer/consumer process reserved
0.445 GiB on the 145 RTX 4090 D.

Logs and output artifacts are under
`/mnt/pami202/zhuyin/dynamic/debug/workspace-environments/` in the
`torch_cuda129-b9232db`, `translation_quality_cuda129-9d458a5` and
`dac_cuda129-68e0e00` directories.

## Publication

The following `by-profile` links were atomically published and then validated
through the real `jobs/env.sh` entry on both 144 and 145:

- six shared profiles point to the `py312-cu129-torch` prefix;
- `translation_quality` points to the new pami202 schema 2 prefix;
- `dac` and `dac_training` point to the isolated pami202 DAC prefix.

Existing processes retain their already loaded runtimes; the link change only
affects new activations.

## DAC Gate Closure

The upstream DAC model exposes `hop_length=np.int64(512)`. AnyTrain `96ed604`
updated the generic `model_frame_rate()` numeric helper to accept `numbers.Real`
while still rejecting `bool`, with regression coverage for NumPy frame-rate,
hop-length and downsampling-ratio metadata. Its complete suite passed 1,335
tests with five skips and 356 subtests; Ruff and BasedPyright also passed.

After the real public tokenizer and training-consumer smokes passed, both DAC
indexes were atomically published. Fresh `jobs/env.sh` activation for both
profiles resolved `dac_cuda129` on 144 and 145.

## Local Validation

After the final runtime split, the complete Workspace suite passed 770 tests,
and the focused environment suite passed 55 tests. Ruff, BasedPyright and all
affected shell syntax checks passed. The final AnyTrain gate is recorded above.
