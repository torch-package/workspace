from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from anydataset.types import Role

from scripts.qwen_tts import speaker_grid_smoke as speaker_grid


def test_parser_does_not_resolve_default_root_when_output_dirs_are_supplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_asset_root(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("asset_root should not be called.")

    output_dir = tmp_path / "store"
    export_dir = tmp_path / "wavs"
    monkeypatch.setattr(speaker_grid, "asset_root", fail_asset_root)

    args = speaker_grid.parse_args(
        ["--output-dir", str(output_dir), "--export-dir", str(export_dir)]
    )

    assert args.output_dir == output_dir
    assert args.export_dir == export_dir
    assert not hasattr(args, "audio_format")
    assert not hasattr(args, "opus_compression_level")
    assert not hasattr(args, "device_map")
    assert not hasattr(args, "overwrite")
    assert args.num_workers == 2
    assert args.prefetch_factor == 2
    assert args.write_workers == 2
    assert args.write_prefetch == 4


def test_parser_derives_output_dirs_from_explicit_root(tmp_path: Path) -> None:
    root = tmp_path / "smoke"

    args = speaker_grid.parse_args(["--root", str(root)])

    assert args.output_dir == root / "store"
    assert args.export_dir == root / "wavs"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], "auto"),
        (["--device", "cuda:2"], "cuda:2"),
        (["--devices", "cuda:0", "cuda:1"], ("cuda:0", "cuda:1")),
    ],
)
def test_config_preserves_single_or_replica_device_request(
    tmp_path: Path,
    arguments: list[str],
    expected: str | tuple[str, ...],
) -> None:
    config = speaker_grid.config_from_args(
        speaker_grid.parse_args(["--root", str(tmp_path / "smoke"), *arguments])
    )

    assert config.devices == expected


def test_parser_rejects_auto_inside_explicit_replica_list(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        speaker_grid.parse_args(
            ["--root", str(tmp_path / "smoke"), "--devices", "auto", "cuda:1"]
        )


def test_config_rejects_nested_output_and_export_paths(tmp_path: Path) -> None:
    args = speaker_grid.parse_args(
        [
            "--output-dir",
            str(tmp_path / "run"),
            "--export-dir",
            str(tmp_path / "run" / "wavs"),
        ]
    )

    with pytest.raises(ValueError, match="overlap or nest"):
        speaker_grid.config_from_args(args)


def test_writes_content_addressed_debug_manifest(tmp_path: Path) -> None:
    dataset = speaker_grid.SmokeSpeakerGridDataset(
        ("first", "second"),
        ("Vivian", "Ryan"),
    )

    path = speaker_grid.write_speaker_grid_manifest(
        tmp_path,
        rows=dataset.source_rows,
        speaker_ids=dataset.speaker_ids,
    )

    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert entries == [
        {
            "flat_index": flat_index,
            "source_index": source_index,
            "sample_id": dataset.source_rows[source_index].sample_id,
            "role": Role.DEFAULT.value,
            "speaker_id": speaker_id,
        }
        for source_index in range(2)
        for speaker_id in dataset.speaker_ids
        for flat_index in [source_index * 2 + dataset.speaker_ids.index(speaker_id)]
    ]


def test_materialize_uses_pinned_shared_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {}

    class FakeBinding:
        def write(self, options, **kwargs):
            calls["options"] = options
            calls.update(kwargs)
            return tmp_path / "store"

    class AlternateFactory:
        def __init__(
            self,
            speaker_ids: tuple[str, ...],
            *,
            cache_dir: Path | None,
            local_files_only: bool,
            provider_id: str,
        ) -> None:
            self.speaker_ids = speaker_ids
            self.cache_dir = cache_dir
            self.local_files_only = local_files_only
            self.provider_id = provider_id

    device_calls: list[object] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        device_calls.append(devices)
        return ("cpu",)

    def binding(_config, dataset_factory, *, provider_factory):
        calls["provider_factory"] = provider_factory
        calls["dataset_factory"] = dataset_factory
        return FakeBinding()

    monkeypatch.setattr(speaker_grid, "_binding", binding)
    monkeypatch.setattr(speaker_grid, "resolve_devices", resolve_devices)
    monkeypatch.setattr(speaker_grid, "qwen_speech_provider", AlternateFactory)
    config = replace(_config(tmp_path), devices=("cuda:0", "cuda:1"))

    result = speaker_grid.materialize(config)

    assert result == tmp_path / "store"
    assert device_calls == [("cuda:0", "cuda:1")]
    assert calls["provider_factory"].provider_id == speaker_grid.PROVIDER_ID
    dataset = calls["dataset_factory"]()
    assert speaker_grid.smoke_input_id(dataset).startswith("qwen-speaker-grid-smoke-input-v1:")
    assert calls["devices"] == ("cpu",)


def test_export_closes_grid_when_wav_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = False

    class FakeGrid:
        source_indices = (0,)
        speaker_ids = ("Vivian",)
        text_roles = (Role.DEFAULT,)

        def __enter__(self):
            return self

        def __exit__(self, _exc_type, _exc, _traceback):
            nonlocal closed
            closed = True

        def select(self, *, source: int):
            assert source == 0
            block = SimpleNamespace(
                waveforms=torch.ones(1, 1, 1, 4),
                sample_rate=24_000,
                lengths=torch.tensor([[4]]),
                roles=(Role.DEFAULT,),
                speaker_ids=("Vivian",),
                texts=("hello",),
            )
            return SimpleNamespace(load=lambda: block)

    grid = FakeGrid()
    view = SimpleNamespace(load=lambda: grid)
    monkeypatch.setattr(speaker_grid, "qwen_speaker_grid", lambda **_kwargs: view)

    def fail_write(*_args, **_kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(speaker_grid, "write_wav", fail_write)

    with pytest.raises(RuntimeError, match="write failed"):
        speaker_grid.export_grouped_wavs(
            root=tmp_path / "store",
            export_dir=tmp_path / "wavs",
            split="train",
        )

    assert closed
    assert not (tmp_path / "wavs").exists()


def _config(tmp_path: Path) -> speaker_grid.SpeakerGridConfig:
    return speaker_grid.SpeakerGridConfig(
        texts=("hello",),
        speaker_ids=("Vivian",),
        output_dir=tmp_path / "store",
        export_dir=tmp_path / "wavs",
        split="train",
    )
