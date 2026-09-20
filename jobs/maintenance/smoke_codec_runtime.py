#!/usr/bin/env python3
"""Smoke-test BiCodec and GLM-4 on one expanded torch_cuda129 prefix."""

from __future__ import annotations

import argparse

import torch


def _require_cuda(device: str) -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for codec runtime smoke.")
    parsed = torch.device(device)
    if parsed.type != "cuda":
        raise SystemExit(f"expected a CUDA device, got {device!r}")
    return parsed


def _smoke_bicodec(device: torch.device) -> None:
    import sparktts  # noqa: F401
    from anytrain.audio.codec import audio_backend_identity, audio_spec
    from anytrain.audio.codec.bicodec.codec import BiCodec
    from anytrain.audio.codec.bicodec.detokenizer import represent_detokenizer

    from zhuyin.models import BICODEC

    source = BICODEC.ensure(local_files_only=True)
    backend = BiCodec.from_pretrained(
        model_dir=source,
        revision=BICODEC.revision,
        device=str(device),
        local_files_only=True,
    )
    detokenizer = represent_detokenizer(
        backend, audio_spec("bicodec"), audio_backend_identity("bicodec")
    )
    semantic = torch.zeros(1, 8, dtype=torch.long, device=device)
    global_codes = torch.zeros(1, 32, dtype=torch.long, device=device)
    waveform = detokenizer.detokenize({"semantic": semantic, "global": global_codes})
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise RuntimeError("BiCodec detokenizer smoke returned an unexpected tensor.")
    print("bicodec_ok", flush=True)


def _smoke_glm4(device: torch.device) -> None:
    import importlib.metadata as metadata

    import librosa  # noqa: F401
    import soundfile  # noqa: F401
    from anydataset.types import AudioView

    observed_librosa = metadata.version("librosa")
    if observed_librosa != "0.10.2":
        raise RuntimeError(f"librosa {observed_librosa} != 0.10.2")
    observed_soundfile = metadata.version("soundfile")
    # torch_cuda129 pins soundfile>=0.13.1 to satisfy longcat-audio-codec.
    major_minor = tuple(int(part) for part in observed_soundfile.split(".")[:2])
    if major_minor < (0, 13):
        raise RuntimeError(f"soundfile {observed_soundfile} does not satisfy >=0.13.1")

    from zhuyin._model_factories import audio_tokenizer_factory

    provider = audio_tokenizer_factory("glm4")(str(device))
    sample_rate = 16_000
    waveform = torch.zeros(sample_rate, dtype=torch.float32)
    # AudioTokenizerProvider.forward takes AudioView maps, not Sample.
    glm_view = provider({AudioView.WAVEFORM: (waveform, sample_rate)})
    if not isinstance(glm_view, torch.Tensor) or glm_view.ndim != 2:
        raise RuntimeError(f"GLM4 tokenizer smoke returned unexpected view: {type(glm_view)!r}")
    print("glm4_ok", glm_view.shape[-1], "frames", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage",
        choices=("all", "bicodec", "glm4"),
        default="all",
    )
    args = parser.parse_args(argv)
    device = _require_cuda(args.device)
    if args.stage in {"all", "bicodec"}:
        _smoke_bicodec(device)
    if args.stage in {"all", "glm4"}:
        _smoke_glm4(device)
    print("codec_runtime_smoke_ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
