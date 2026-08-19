from __future__ import annotations

import json
import sys
import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from anydataset.types import AudioItem, AudioView, Modality, Role

from scripts.common_voice.bicodec_costs import (
    CostSidecar,
    build_costs,
    migrate_legacy_costs,
    parse_args,
    read_costs,
    validate_costs,
    write_costs,
)


class _Dataset:
    def __init__(self, root: Path, files: list[str]) -> None:
        self.spec = SimpleNamespace(path=str(root))
        self.samples = [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.FILE: root / relative}
                )
            }
            for relative in files
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def test_build_costs_uses_public_file_views_and_anytrain_estimator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav", "en/clips/b.wav"])
    calls: list[str] = []

    class _Container:
        def __init__(self, stream: SimpleNamespace) -> None:
            self.streams = SimpleNamespace(audio=(stream,))

        def __enter__(self) -> _Container:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def open_audio(path: str, *, mode: str) -> _Container:
        assert mode == "r"
        calls.append(path)
        if path.endswith("a.wav"):
            stream = SimpleNamespace(
                sample_rate=8_000,
                duration=8_000,
                time_base=Fraction(1, 8_000),
            )
        else:
            stream = SimpleNamespace(
                sample_rate=16_000,
                duration=32_000,
                time_base=Fraction(1, 16_000),
            )
        return _Container(stream)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_audio))

    sidecar = build_costs(
        dataset,
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )

    assert sidecar.costs == (49, 99)
    assert sidecar.tokenizer == "bicodec"
    assert sidecar.source_id == "common-voice-v1:test"
    assert sidecar.rows_id.startswith("common-voice-cost-rows-v1:")
    assert sidecar.estimator_id.startswith("audio-token-planning-v1:")
    assert calls == [
        str(root / "en/clips/a.wav"),
        str(root / "en/clips/b.wav"),
    ]


def test_build_costs_requires_finite_audio_header_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav"])

    class _Container:
        streams = SimpleNamespace(
            audio=(SimpleNamespace(sample_rate=16_000, duration=None, time_base=None),)
        )

        def __enter__(self) -> _Container:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda _path, *, mode: _Container()),
    )

    with pytest.raises(ValueError, match="no finite duration metadata"):
        build_costs(
            dataset,
            tokenizer="bicodec",
            source_id="common-voice-v1:test",
        )


def test_build_costs_uses_explicit_stream_frame_count_without_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav"])

    class _Container:
        streams = SimpleNamespace(
            audio=(SimpleNamespace(sample_rate=16_000, frames=12_345, duration=None),)
        )

        def __enter__(self) -> _Container:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda _path, *, mode: _Container()),
    )

    sidecar = build_costs(
        dataset,
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )

    assert sidecar.costs == (38,)


def test_build_costs_ceils_fractional_header_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav"])

    class _Container:
        streams = SimpleNamespace(
            audio=(
                SimpleNamespace(
                    sample_rate=8_000,
                    duration=2_319,
                    time_base=Fraction(1, 16_000),
                ),
            )
        )

        def __enter__(self) -> _Container:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda _path, *, mode: _Container()),
    )

    sidecar = build_costs(
        dataset,
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )

    assert sidecar.costs == (7,)


def test_build_costs_reads_real_pyav_audio_header(tmp_path: Path) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    relative = "en/clips/a.wav"
    path = root / relative
    path.parent.mkdir(parents=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8_000)
        audio.writeframes(b"\0\0" * 8_001)

    sidecar = build_costs(
        _Dataset(root, [relative]),
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )

    assert sidecar.costs == (49,)


def test_cost_validation_rejects_source_order_and_estimator_drift(tmp_path: Path) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav", "en/clips/b.wav"])
    sidecar = migrate_legacy_costs(
        dataset,
        (49, 99),
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )

    assert validate_costs(
        sidecar,
        dataset,
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    ) == (49, 99)

    reordered = _Dataset(root, ["en/clips/b.wav", "en/clips/a.wav"])
    with pytest.raises(ValueError, match="ordered row identity"):
        validate_costs(
            sidecar,
            reordered,
            tokenizer="bicodec",
            source_id="common-voice-v1:test",
        )
    with pytest.raises(ValueError, match="source_id"):
        validate_costs(
            sidecar,
            dataset,
            tokenizer="bicodec",
            source_id="common-voice-v1:other",
        )

    drifted = CostSidecar(
        tokenizer=sidecar.tokenizer,
        source_id=sidecar.source_id,
        rows_id=sidecar.rows_id,
        sample_count=sidecar.sample_count,
        estimator_id="audio-token-planning-v1:drifted",
        costs=sidecar.costs,
    )
    with pytest.raises(ValueError, match="estimator_id"):
        validate_costs(
            drifted,
            dataset,
            tokenizer="bicodec",
            source_id="common-voice-v1:test",
        )


def test_cost_sidecar_round_trip_and_legacy_arrays_are_explicit(tmp_path: Path) -> None:
    root = tmp_path / "cv-corpus-24.0-2025-12-05"
    dataset = _Dataset(root, ["en/clips/a.wav", "en/clips/b.wav"])
    sidecar = migrate_legacy_costs(
        dataset,
        (49, 99),
        tokenizer="bicodec",
        source_id="common-voice-v1:test",
    )
    output = tmp_path / "nested" / "costs.json"

    assert write_costs(sidecar, output) == output
    assert read_costs(output) == sidecar
    assert json.loads(output.read_text(encoding="utf-8"))["schema_version"] == 1

    output.write_text("[49,99]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        read_costs(output)


def test_cost_sidecar_rejects_unsupported_tokenizer_and_invalid_costs(
    tmp_path: Path,
) -> None:
    dataset = _Dataset(tmp_path, ["en/clips/a.wav"])

    with pytest.raises(ValueError, match="bicodec, glm4"):
        migrate_legacy_costs(
            dataset,
            (1,),
            tokenizer="longcat",
            source_id="source",
        )
    with pytest.raises(ValueError, match="positive"):
        migrate_legacy_costs(
            dataset,
            (0,),
            tokenizer="bicodec",
            source_id="source",
        )


@pytest.mark.parametrize("schema_version", (True, 1.0, "1"))
def test_cost_sidecar_rejects_non_integer_schema_version(
    schema_version: object,
) -> None:
    value = CostSidecar(
        tokenizer="bicodec",
        source_id="source",
        rows_id="rows",
        sample_count=1,
        estimator_id="estimator",
        costs=(1,),
    ).to_dict()
    value["schema_version"] = schema_version

    with pytest.raises(TypeError, match="schema_version must be an integer"):
        CostSidecar.from_dict(value)


def test_cost_sidecar_cli_rejects_non_positive_progress_interval(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--root",
                str(tmp_path),
                "--output",
                str(tmp_path / "costs.json"),
                "--progress-every",
                "0",
            ]
        )
