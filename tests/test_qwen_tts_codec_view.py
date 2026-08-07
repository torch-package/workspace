from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
import torch
from anydataset.types import AudioView, Modality, Role, TextMeta, TextView
from anytrain.audio.codec import SemanticGlobalCodec, SemanticGlobalCodes

from scripts.wmt19.qwen_tts import codec_view as script
from zhuyin.datasets.wmt19 import _qwen_tts_resource as resource
from zhuyin.datasets.wmt19.qwen_tts import (
    speaker_grid_manifest_path,
)
from zhuyin.datasets.wmt19 import qwen_tts


def test_bicodec_provider_writes_structured_audio_view() -> None:
    class FakeCodec:
        def tokenize(self, audio: torch.Tensor, sample_rate: int) -> SemanticGlobalCodes:
            assert audio.shape == (1, 1, 4)
            assert sample_rate == 16_000
            return SemanticGlobalCodes(
                semantic=torch.tensor([[[1], [2]]]),
                global_codes=torch.tensor([[[3], [4], [5]]]),
            )

    provider = script.BiCodecProvider(cast(SemanticGlobalCodec, FakeCodec()))

    value = provider({AudioView.WAVEFORM: (torch.ones(1, 4), 16_000)})

    assert provider.output is AudioView.BICODEC
    assert set(value) == {"semantic", "global"}
    assert torch.equal(value["semantic"], torch.tensor([[1], [2]]))
    assert torch.equal(value["global"], torch.tensor([[3], [4], [5]]))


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
    selections: list[tuple[int, Role, str | None]] = []
    loads: list[AudioView | None] = []

    class FakeSelection:
        @staticmethod
        def load(*, view: AudioView | None = None) -> object:
            loads.append(view)
            return object()

    class FakeGrid:
        cells = [object()]
        flat_sample_count = 1
        speaker_ids = ("vivian",)
        source_indices = (0,)
        text_roles = (Role.SOURCE,)

        @staticmethod
        def __len__() -> int:
            return 1

        @staticmethod
        def select(
            *,
            source: int,
            text: Role,
            speaker: str | None = None,
        ) -> FakeSelection:
            selections.append((source, text, speaker))
            return FakeSelection()

    class FakeView:
        @staticmethod
        def load() -> FakeGrid:
            return FakeGrid()

    class FailingMaterializer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("ready codec view should not be rematerialized")

    monkeypatch.setattr(script, "ViewMaterializer", FailingMaterializer)
    monkeypatch.setattr(
        qwen_tts,
        "speaker_grid",
        lambda **kwargs: calls.append(kwargs) or FakeView(),
    )

    output = script.materialize_qwen_tts_codec_grid(
        input_root=input_root,
        output_root=output_root,
        codec="bicodec",
    )

    assert output == output_root
    assert speaker_grid_manifest_path(output_root).read_bytes() == (
        speaker_grid_manifest_path(input_root).read_bytes()
    )
    assert calls == [
        {"codec": qwen_tts.Codec.BICODEC, "root": output_root, "split": "train"}
    ]
    assert selections == [(0, Role.SOURCE, "vivian")]
    assert loads == [AudioView.BICODEC]


def test_prepare_codec_view_delegates_to_typed_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[script.CodecViewConfig] = []

    def fake_materialize(config: script.CodecViewConfig) -> None:
        calls.append(config)

    monkeypatch.setattr(script, "_materialize_codec_view", fake_materialize)
    args = script.parse_args(
        [
            "--input-root",
            str(tmp_path / "base"),
            "--output-root",
            str(tmp_path / "codec"),
            "--codec",
            "longcat",
        ]
    )
    config = script.config_from_args(args)

    assert script.prepare_codec_view(config) == tmp_path / "codec"
    assert calls == [config]
    assert script.run_config(config) == {
        "input_root": str(tmp_path / "base"),
        "output_root": str(tmp_path / "codec"),
        "codec": "longcat",
        "split": "train",
        "devices": "auto",
        "max_shard_samples": 100_000,
        "batch_size": 8,
        "num_workers": 4,
        "read_prefetch": 2,
        "write_workers": 4,
        "write_prefetch": 8,
    }


def test_codec_view_config_normalizes_execution_settings(tmp_path: Path) -> None:
    config = script.codec_view_config(
        input_root=tmp_path / "base",
        output_root=tmp_path / "codec",
        codec="bicodec",
        num_workers=0,
        read_prefetch=8,
        write_workers=0,
        write_prefetch=16,
    )

    assert config.input_root == tmp_path / "base"
    assert config.output_root == tmp_path / "codec"
    assert config.codec is qwen_tts.Codec.BICODEC
    assert config.num_workers == 0
    assert config.read_prefetch is None
    assert config.write_workers == 0
    assert config.write_prefetch is None


def test_ready_codec_view_rejects_empty_validated_grid(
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

    class FakeGrid:
        cells: tuple[object, ...] = ()
        flat_sample_count = 0
        speaker_ids: tuple[str, ...] = ()

        @staticmethod
        def __len__() -> int:
            return 0

    class FakeView:
        @staticmethod
        def load() -> FakeGrid:
            return FakeGrid()

    monkeypatch.setattr(
        qwen_tts,
        "speaker_grid",
        lambda **_kwargs: FakeView(),
    )

    with pytest.raises(ValueError, match="grid is empty"):
        script.materialize_qwen_tts_codec_grid(
            input_root=input_root,
            output_root=output_root,
            codec="bicodec",
        )


def test_codec_view_keeps_grid_text_metadata() -> None:
    requirement = script.flat_text_schema()[(Role.DEFAULT, Modality.TEXT)]

    assert requirement.views == frozenset({TextView.TEXT, TextView.SPEAKERS})
    assert requirement.meta == frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG})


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


def test_codec_view_parser_defaults_roots_from_resource_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource, "datasets_home", lambda: tmp_path / "datasets")

    args = script.parse_args(
        [
            "--codec",
            "longcat",
            "--variant",
            "train_2_3",
        ]
    )

    config = script.config_from_args(args)

    assert args.input_root is None
    assert args.output_root is None
    assert config.input_root == (
        tmp_path / "datasets" / "wmt19/qwen_tts/speaker_grid/waveform" / "train_2_3"
    )
    assert config.output_root == (
        tmp_path
        / "datasets"
        / "wmt19/qwen_tts/speaker_grid/codec/longcat"
        / "train_2_3"
    )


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
    speaker_grid_manifest_path(root).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
