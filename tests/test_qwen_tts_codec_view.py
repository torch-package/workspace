from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

import pytest
import torch
from anydataset.types import AudioView, Modality, Role, TextMeta, TextView
from anytrain.codec import SemanticAcousticCodes

from zhuyin.datasets.qwen_tts_speech import QwenCodec

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_qwen_tts_codec_view.py"
sys.path.insert(0, str(SCRIPTS_DIR))


class _CodecScript(Protocol):
    BiCodecProvider: type

    def parse_args(self, argv: Sequence[str] | None = None) -> argparse.Namespace: ...

    def prepare_codec_view(self, args: argparse.Namespace) -> Path: ...

    def flat_text_schema(self) -> Mapping[Any, Any]: ...


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_qwen_tts_codec_view", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = cast(_CodecScript, cast(object, _load_script()))


def test_bicodec_provider_writes_structured_audio_view() -> None:
    class FakeCodec:
        def tokenize(self, audio: torch.Tensor, sample_rate: int) -> SemanticAcousticCodes:
            assert audio.shape == (1, 1, 4)
            assert sample_rate == 16_000
            return SemanticAcousticCodes(
                semantic=torch.tensor([[[1], [2]]]),
                acoustic=torch.tensor([[[3], [4], [5]]]),
            )

    provider = script.BiCodecProvider(FakeCodec())

    value = provider({AudioView.WAVEFORM: (torch.ones(1, 4), 16_000)})

    assert provider.output is AudioView.BICODEC
    assert torch.equal(value["semantic"], torch.tensor([[1], [2]]))
    assert torch.equal(value["acoustic"], torch.tensor([[3], [4], [5]]))


def test_ready_codec_view_copies_and_validates_grid_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_root = tmp_path / "base"
    output_root = tmp_path / "bicodec"
    input_root.mkdir()
    output_root.mkdir()
    _write_manifest(input_root)
    (output_root / "manifest.json").write_text("{}", encoding="utf-8")
    (output_root / "_READY").touch()
    calls: list[dict[str, object]] = []
    module = cast(ModuleType, cast(object, script))
    monkeypatch.setattr(
        module,
        "qwen_tts_speaker_codec_grid",
        lambda **kwargs: calls.append(kwargs),
    )
    args = script.parse_args(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--codec",
            "bicodec",
        ]
    )

    output = script.prepare_codec_view(args)

    assert output == output_root
    assert (output_root / "role_speaker_manifest.jsonl").read_bytes() == (
        input_root / "role_speaker_manifest.jsonl"
    ).read_bytes()
    assert calls == [
        {"codec": QwenCodec.BICODEC, "root": output_root, "split": "train"}
    ]


def test_codec_view_keeps_grid_text_metadata() -> None:
    requirement = script.flat_text_schema()[(Role.DEFAULT, Modality.TEXT)]

    assert requirement.views == frozenset({TextView.TEXT, TextView.SPEAKERS})
    assert requirement.meta == frozenset({TextMeta.SOURCE_INDEX})


def test_codec_view_parser_has_no_fixed_speaker_filters(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--input-root",
                str(tmp_path / "base"),
                "--output-root",
                str(tmp_path / "codec"),
                "--codec",
                "bicodec",
                "--speaker-id",
                "vivian",
            ]
        )


def test_codec_view_parser_uses_parallel_defaults(tmp_path: Path) -> None:
    args = script.parse_args(
        [
            "--input-root",
            str(tmp_path / "base"),
            "--output-root",
            str(tmp_path / "codec"),
            "--codec",
            "bicodec",
        ]
    )

    assert args.batch_size == 8
    assert args.num_workers == 4
    assert args.read_prefetch == 2
    assert args.write_workers == 4
    assert args.write_prefetch == 8


def _write_manifest(root: Path) -> None:
    entries = (
        (0, Role.SOURCE, "vivian"),
        (0, Role.SOURCE, "ryan"),
        (0, Role.TARGET, "vivian"),
        (0, Role.TARGET, "ryan"),
    )
    lines = [
        json.dumps(
            {
                "flat_index": flat_index,
                "source_index": source_index,
                "role": role.value,
                "speaker_id": speaker_id,
            }
        )
        for flat_index, (source_index, role, speaker_id) in enumerate(entries)
    ]
    (root / "role_speaker_manifest.jsonl").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
