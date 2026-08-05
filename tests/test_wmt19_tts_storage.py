from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)

from scripts.wmt19_tts import prepare as tts_prepare
from scripts.wmt19_tts import storage


def test_audio_storage_metric_computes_raw_and_pcm16_wav_bytes() -> None:
    metric = storage.audio_storage_metric(
        torch.zeros((2, 100), dtype=torch.float32),
        24_000,
        flac_bytes=321,
        pcm_bits=16,
        probe_opus=False,
        opus_compression_level=0.8,
    )

    assert metric["waveform_raw_bytes"] == 800
    assert metric["wav_pcm16_bytes"] == 444
    assert metric["wav_pcm_bytes"] == 444
    assert metric["flac_bytes"] == 321
    assert metric["channels"] == 2
    assert metric["sample_count"] == 100
    assert "ogg_opus_bytes" not in metric


def test_audio_storage_metric_records_sparse_opus_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_ogg_opus_bytes", lambda *_args, **_kwargs: 1234)

    metric = storage.audio_storage_metric(
        torch.zeros((1, 240), dtype=torch.float32),
        24_000,
        flac_bytes=456,
        pcm_bits=16,
        probe_opus=True,
        opus_compression_level=0.8,
    )

    assert metric["ogg_opus_bytes"] == 1234
    assert cast(float, metric["opus_probe_seconds"]) >= 0
    assert "opus_probe_error" not in metric


def test_audio_storage_metric_does_not_raise_when_opus_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("encoder unavailable")

    monkeypatch.setattr(storage, "_ogg_opus_bytes", fail)

    metric = storage.audio_storage_metric(
        torch.zeros((1, 240), dtype=torch.float32),
        24_000,
        flac_bytes=456,
        pcm_bits=16,
        probe_opus=True,
        opus_compression_level=0.8,
    )

    assert "encoder unavailable" in cast(str, metric["opus_probe_error"])
    assert "ogg_opus_bytes" not in metric


def test_storage_monitor_aggregates_workers_and_projects_wav_vs_opus(
    tmp_path: Path,
) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    (metrics_dir / "provider_cuda_0.jsonl").write_text(
        json.dumps(
            _row(
                ended_at=10.0,
                source=(12_000, 6_000, 4_000, 2_000),
                target=(20_000, 10_000, 6_000, 3_000),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (metrics_dir / "provider_cuda_1.jsonl").write_text(
        json.dumps(
            _row(
                ended_at=20.0,
                source=(14_000, 7_000, 4_500, 2_200),
                target=(22_000, 11_000, 6_500, 3_300),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    monitor = storage.StorageProjectionMonitor(
        metrics_dir,
        expected_pairs=10,
        output_dir=metrics_dir,
        interval=0,
        ema_alpha=0.5,
        pcm_bits=16,
        opus_compression_level=0.8,
        free_space_path=tmp_path,
    )

    monitor.start()
    monitor.stop()
    summary = monitor.summary()

    assert summary["available"] is True
    assert summary["observed_pairs"] == 2
    assert summary["expected_audio"] == 20
    formats = cast(dict[str, dict[str, Any]], summary["formats"])
    wav = formats["wav_pcm"]
    flac = formats["flac"]
    opus = formats["ogg_opus"]
    assert wav["observations"] == 4
    assert wav["projected_payload_bytes"] == 170_000
    assert flac["projected_payload_bytes"] == 105_000
    assert opus["projected_payload_bytes"] == 52_500
    comparison = cast(dict[str, Any], summary["comparison"])
    assert comparison["wav_over_opus_ratio"] == pytest.approx(170_000 / 52_500)
    assert cast(dict[str, Any], summary["disk"])["available"] is True
    report = metrics_dir / "storage_projection.jsonl"
    assert report.is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["final"] is True


def test_storage_monitor_does_not_double_count_and_waits_for_complete_lines(
    tmp_path: Path,
) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    path = metrics_dir / "provider_cuda_0.jsonl"
    payload = json.dumps(
        _row(
            ended_at=10.0,
            source=(12_000, 6_000, 4_000, None),
            target=(20_000, 10_000, 6_000, None),
        )
    )
    path.write_text(payload, encoding="utf-8")
    monitor = storage.StorageProjectionMonitor(
        metrics_dir,
        expected_pairs=10,
        output_dir=metrics_dir,
        interval=0,
        ema_alpha=0.1,
        pcm_bits=16,
        opus_compression_level=0.8,
    )

    monitor.start()
    assert monitor.refresh()["observed_pairs"] == 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert monitor.refresh()["observed_pairs"] == 1
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{malformed}\n")
        handle.write(payload + "\n")
    assert monitor.refresh()["observed_pairs"] == 2
    assert monitor.refresh()["observed_pairs"] == 2
    monitor.stop()

    summary = monitor.summary()
    assert "JSONDecodeError" in cast(list[str], summary["errors"])[0]
    formats = cast(dict[str, dict[str, Any]], summary["formats"])
    assert formats["ogg_opus"]["available"] is False


def test_prepare_storage_config_and_stable_probe_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(tmp_path / "wmt19_tts"),
                "--storage-log-interval",
                "5",
                "--storage-ema-alpha",
                "0.2",
                "--storage-opus-probe-every",
                "17",
                "--storage-opus-compression-level",
                "0.6",
            ]
        )
    )

    assert config.storage_log_interval == 5.0
    assert config.storage_ema_alpha == 0.2
    assert config.storage_opus_probe_every == 17
    assert config.storage_opus_compression_level == 0.6
    assert config.audio_format == "flac"
    assert config.pcm_bits == 16
    assert config.max_shard_bytes == 1 << 30
    assert tts_prepare.should_probe_opus(
        "source",
        "target",
        sample_index=0,
        every=17,
    )
    first = tts_prepare.should_probe_opus(
        "source",
        "target",
        sample_index=100,
        every=17,
    )
    assert first is tts_prepare.should_probe_opus(
        "source",
        "target",
        sample_index=999,
        every=17,
    )


def test_provider_disables_opus_probe_after_encoder_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[bool] = []

    class FakeProvider:
        reference_role: Role | None = None

        def __call__(self, _views: dict[Any, Any]) -> AudioItem:
            return AudioItem(
                views={AudioView.WAVEFORM: (torch.zeros((1, 4)), 10)},
            )

    def metric(
        _waveform: torch.Tensor,
        _sample_rate: int,
        *,
        flac_bytes: int,
        pcm_bits: int,
        probe_opus: bool,
        opus_compression_level: float,
    ) -> dict[str, object]:
        assert opus_compression_level == 0.8
        assert flac_bytes == len(b"fake-flac")
        assert pcm_bits == 16
        probes.append(probe_opus)
        result: dict[str, object] = {
            "waveform_raw_bytes": 16,
            "wav_pcm16_bytes": 52,
            "wav_pcm_bytes": 52,
            "flac_bytes": flac_bytes,
        }
        if probe_opus:
            result["opus_probe_error"] = "encoder unavailable"
            result["opus_probe_seconds"] = 0.01
        return result

    monkeypatch.setattr(tts_prepare, "audio_storage_metric", metric)
    monkeypatch.setattr(
        tts_prepare,
        "encode_audio_file",
        lambda item, **_kwargs: AudioItem(
            views={AudioView.FILE: FileBytes(b"fake-flac", ".flac")},
            meta=item.meta,
        ),
    )
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, FakeProvider()),
        reference_seconds=None,
        device="cuda:0",
        storage_opus_probe_every=1,
    )
    sample: Sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
    }

    provider(sample)
    provider(sample)

    assert probes == [True, True, False, False]


def _row(
    *,
    ended_at: float,
    source: tuple[int, int, int, int | None],
    target: tuple[int, int, int, int | None],
) -> dict[str, object]:
    return {
        "ended_at_unix": ended_at,
        "source_audio": {"storage": _metric(*source)},
        "target_audio": {"storage": _metric(*target)},
    }


def _metric(raw: int, wav: int, flac: int, opus: int | None) -> dict[str, object]:
    result: dict[str, object] = {
        "waveform_raw_bytes": raw,
        "wav_pcm16_bytes": wav,
        "wav_pcm_bytes": wav,
        "flac_bytes": flac,
    }
    if opus is not None:
        result["ogg_opus_bytes"] = opus
        result["opus_probe_seconds"] = 0.01
    return result
