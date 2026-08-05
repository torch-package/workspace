from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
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

from scripts.wmt19_tts import codec_view as codec_prepare
from scripts.wmt19_tts import filter as filter_wmt19_tts
from scripts.wmt19_tts import filter_speech as speech_filter
from scripts.wmt19_tts import filter_speech_translation as speech_translation_filter
from scripts.wmt19_tts import filter_translation as translation_filter
from scripts.wmt19_tts import prepare as prepare_wmt19_tts
from scripts.wmt19_tts import store as wmt19_store

tts_prepare = prepare_wmt19_tts


@pytest.fixture(autouse=True)
def _fake_flac_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    def encode(
        item: AudioItem,
        *,
        audio_format: str,
        pcm_bits: int,
    ) -> AudioItem:
        assert audio_format == "flac"
        assert pcm_bits in {16, 24}
        return AudioItem(
            views={AudioView.FILE: FileBytes(b"fake-flac", suffix=".flac")},
            meta=item.meta,
        )

    monkeypatch.setattr(tts_prepare, "encode_audio_file", encode)


class FakeView:
    def __init__(self, dataset: list[object], call: dict[str, Any]) -> None:
        self.dataset = dataset
        self.call = call

    def filter(self, value: object) -> FakeView:
        self.call["filter"] = value
        return self

    def load(self) -> list[object]:
        self.call["loaded"] = True
        return self.dataset


def test_prepare_parser_does_not_accept_filter_options() -> None:
    with pytest.raises(SystemExit):
        prepare_wmt19_tts.parse_args(["--quality-device", "cpu"])


def test_codec_view_parser_accepts_longcat_options() -> None:
    args = codec_prepare.parse_args(["longcat", "--batch-size", "8"])

    assert args.codec == "longcat"
    assert args.batch_size == 8


def test_filter_entry_forwards_translation_options() -> None:
    args = filter_wmt19_tts.parse_args(["translation", "--selected-labels", "accept"])

    assert args.task == "translation"
    assert args.args == ["--selected-labels", "accept"]


def test_prepare_tts_parser_does_not_accept_longcat_options() -> None:
    with pytest.raises(SystemExit):
        tts_prepare.parse_args(["--longcat-decoder", "16k_4codebooks"])


def test_prepare_tts_parser_accepts_chunk_options() -> None:
    args = tts_prepare.parse_args(
        [
            "--offset",
            "10000",
            "--limit",
            "2000",
            "--cleanup-work",
            "--max-new-samples",
            "128",
            "--snapshot-store",
            "snapshot/base",
            "--tts-commit-samples",
            "16",
            "--tts-write-workers",
            "2",
            "--gpu-sample-interval",
            "2.5",
        ]
    )

    assert args.offset == 10000
    assert args.limit == 2000
    assert args.cleanup_work is True
    assert args.max_new_samples == 128
    assert args.snapshot_store == Path("snapshot/base")
    assert args.tts_commit_samples == 16
    assert args.tts_write_workers == 2
    assert args.gpu_sample_interval == 2.5
    assert args.audio_format == "flac"
    assert args.pcm_bits == 16
    assert args.max_shard_bytes == 1 << 30


def test_prepare_tts_config_resolves_derived_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    root = tmp_path / "wmt19_tts"
    args = tts_prepare.parse_args(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--tts-batch-size",
            "4",
            "--hf-endpoint",
            "https://hf.example.test",
        ]
    )

    config = tts_prepare.config_from_args(args)

    assert config.root == root
    assert config.tts_store == root / "base"
    assert config.reports_dir == root / "reports"
    assert config.split == "dev"
    assert config.tts_batch_size == 4
    assert config.tts_commit_samples == tts_prepare.DEFAULT_TTS_COMMIT_SAMPLES
    assert config.tts_write_workers == 1
    assert config.audio_format == "flac"
    assert config.pcm_bits == 16
    assert config.max_shard_bytes == 1 << 30
    assert config.gpu_sample_interval == 5.0
    assert config.hf_endpoint == "https://hf.example.test"
    assert config.moss.hf_home == tmp_path / "hf"
    run_config = tts_prepare.run_config(config)
    assert run_config["root"] == str(root)
    assert run_config["tts_store"] == str(root / "base")
    assert run_config["audio_format"] == "flac"
    assert run_config["pcm_bits"] == 16
    assert run_config["max_shard_bytes"] == 1 << 30


def test_write_tts_store_snapshots_incremental_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    root = tmp_path / "wmt19_tts"
    snapshot = root / "snapshot" / "base"
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(root),
                "--limit",
                "3",
                "--max-new-samples",
                "2",
                "--snapshot-store",
                str(snapshot),
            ]
        )
    )
    events: list[tuple[Any, ...]] = []

    class FakeWriter:
        def __init__(self, path: Path, **kwargs: Any) -> None:
            self.path = path
            events.append((
                "writer",
                path,
                kwargs["dataset_id"],
                kwargs["provenance"],
            ))

        def write(self, samples: object) -> Path:
            events.append(("text", list(cast(Iterable[Any], samples))))
            return self.path

    class FakeMaterializer:
        def __init__(self, output_dir: Path, **kwargs: Any) -> None:
            self.output_dir = output_dir
            events.append(("materializer", output_dir, kwargs["batch_size"]))
            events.append(
                (
                    "writer_config",
                    kwargs["commit_samples"],
                    kwargs["write_workers"],
                    kwargs["input_id"],
                    kwargs["provider_id"],
                )
            )

        def write(self, **kwargs: Any) -> object:
            dataset_factory = cast(tts_prepare.TextStoreFactory, kwargs["dataset_factory"])
            events.append(
                (
                    "materialize",
                    dataset_factory.path,
                    type(kwargs["provider_factory"]).__name__,
                    kwargs["max_new_samples"],
                    kwargs["finalize"],
                )
            )
            return tts_prepare.MaterializationStatus(
                self.output_dir,
                expected=3,
                completed=2,
            )

        def snapshot(self, output_dir: Path, **kwargs: Any) -> Path:
            dataset_factory = cast(tts_prepare.TextStoreFactory, kwargs["dataset_factory"])
            events.append(("snapshot", output_dir, dataset_factory.path))
            return output_dir

    monkeypatch.setattr(tts_prepare, "DatasetWriter", FakeWriter)
    monkeypatch.setattr(tts_prepare, "SampleMaterializer", FakeMaterializer)
    monkeypatch.setattr(tts_prepare, "is_ready_store", lambda _path: False)
    monkeypatch.setattr(tts_prepare, "store_sample_count", lambda _path: 2)
    monkeypatch.setattr(
        tts_prepare,
        "limited_wmt19_samples",
        lambda **_kwargs: ("s0", "s1", "s2"),
    )
    perf_counter = iter((10.0, 12.0, 15.0, 16.0))
    monkeypatch.setattr(
        tts_prepare,
        "time",
        SimpleNamespace(
            perf_counter=lambda: next(perf_counter),
            time=tts_prepare.time.time,
        ),
    )

    stage = tts_prepare.write_tts_store(config)

    text_store = root / "work" / "base" / "text"
    assert stage["name"] == "tts-snapshot"
    assert stage["path"] == str(snapshot)
    assert stage["sample_count"] == 2
    assert stage["seconds"] == 6.0
    details = cast(dict[str, Any], stage)
    sample_metrics = cast(dict[str, Any], details["sample_metrics"])
    assert sample_metrics["snapshot_seconds"] == 3.0
    assert sample_metrics["end_to_end_seconds"] == 6.0
    assert events == [
        ("materializer", root / "base", 1),
        (
            "writer_config",
            tts_prepare.DEFAULT_TTS_COMMIT_SAMPLES,
            1,
            tts_prepare.tts_input_id(config),
                tts_prepare.moss_tts_provider_id(
                    config.moss,
                    config.tts_reference_seconds,
                    audio_format=config.audio_format,
                    pcm_bits=config.pcm_bits,
                ),
        ),
        (
            "writer",
            text_store,
            tts_prepare.WMT19_TTS,
            {tts_prepare.INPUT_PROVENANCE_KEY: tts_prepare.tts_input_id(config)},
        ),
        ("text", ["s0", "s1", "s2"]),
        ("materialize", text_store, "MossTTSSampleFactory", 2, False),
        ("snapshot", snapshot, text_store),
    ]


def test_write_tts_store_preserves_efficiency_report_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.delenv(tts_prepare.TTS_METRICS_DIR_ENV, raising=False)
    root = tmp_path / "wmt19_tts"
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(root),
                "--limit",
                "1",
                "--gpu-sample-interval",
                "0",
            ]
        )
    )

    class FakeWriter:
        def __init__(self, path: Path, **_kwargs: Any) -> None:
            self.path = path

        def write(self, _samples: object) -> Path:
            return self.path

    class FailingMaterializer:
        def __init__(self, output_dir: Path, **_kwargs: Any) -> None:
            self.output_dir = output_dir

        def write(self, **_kwargs: Any) -> object:
            raise RuntimeError("synthetic failure")

    monkeypatch.setattr(tts_prepare, "DatasetWriter", FakeWriter)
    monkeypatch.setattr(tts_prepare, "SampleMaterializer", FailingMaterializer)
    monkeypatch.setattr(tts_prepare, "is_ready_store", lambda _path: False)
    monkeypatch.setattr(tts_prepare, "store_sample_count", lambda _path: 1)
    monkeypatch.setattr(tts_prepare, "limited_wmt19_samples", lambda **_kwargs: ())

    with pytest.raises(RuntimeError, match="synthetic failure"):
        tts_prepare.write_tts_store(config)

    report = json.loads(
        (root / "reports" / "prepare_tts_failure.json").read_text(
            encoding="utf-8",
        )
    )
    assert report["error"] == {
        "type": "RuntimeError",
        "message": "synthetic failure",
    }
    assert report["gpu"]["overall"]["reason"] == "disabled"
    assert report["sample_metrics"]["sample_count"] == 0
    assert report["sample_metrics"]["event_files"] == 1
    assert tts_prepare.TTS_METRICS_DIR_ENV not in os.environ


def test_write_tts_store_preserves_efficiency_report_when_snapshot_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    root = tmp_path / "wmt19_tts"
    snapshot = root / "snapshot" / "base"
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(root),
                "--limit",
                "1",
                "--max-new-samples",
                "1",
                "--snapshot-store",
                str(snapshot),
                "--gpu-sample-interval",
                "0",
            ]
        )
    )

    class FakeWriter:
        def __init__(self, path: Path, **_kwargs: Any) -> None:
            self.path = path

        def write(self, _samples: object) -> Path:
            return self.path

    class SnapshotFailingMaterializer:
        def __init__(self, output_dir: Path, **_kwargs: Any) -> None:
            self.output_dir = output_dir

        def write(self, **_kwargs: Any) -> object:
            return tts_prepare.MaterializationStatus(
                self.output_dir,
                expected=1,
                completed=1,
            )

        def snapshot(self, *_args: Any, **_kwargs: Any) -> Path:
            raise RuntimeError("snapshot failed")

    monkeypatch.setattr(tts_prepare, "DatasetWriter", FakeWriter)
    monkeypatch.setattr(
        tts_prepare,
        "SampleMaterializer",
        SnapshotFailingMaterializer,
    )
    monkeypatch.setattr(tts_prepare, "is_ready_store", lambda _path: False)
    monkeypatch.setattr(tts_prepare, "store_sample_count", lambda _path: 1)
    monkeypatch.setattr(tts_prepare, "limited_wmt19_samples", lambda **_kwargs: ())

    with pytest.raises(RuntimeError, match="snapshot failed"):
        tts_prepare.write_tts_store(config)

    report = json.loads(
        (root / "reports" / "prepare_tts_failure.json").read_text(
            encoding="utf-8",
        )
    )
    assert report["error"] == {
        "type": "RuntimeError",
        "message": "snapshot failed",
    }
    assert report["sample_metrics"]["event_files"] == 1


def test_write_tts_store_snapshot_only_uses_existing_fragments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    root = tmp_path / "wmt19_tts"
    snapshot = root / "snapshot" / "base"
    text_store = root / "work" / "base" / "text"
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(root),
                "--snapshot-only",
                "--snapshot-store",
                str(snapshot),
            ]
        )
    )
    events: list[tuple[Any, ...]] = []

    class FakeWriter:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("snapshot-only must not rewrite text samples")

    class FakeMaterializer:
        def __init__(self, output_dir: Path, **_kwargs: Any) -> None:
            self.output_dir = output_dir

        def write(self, **_kwargs: Any) -> object:
            raise AssertionError("snapshot-only must not run the provider")

        def snapshot(self, output_dir: Path, **kwargs: Any) -> Path:
            dataset_factory = cast(tts_prepare.TextStoreFactory, kwargs["dataset_factory"])
            events.append(("snapshot", output_dir, dataset_factory.path))
            return output_dir

    monkeypatch.setattr(tts_prepare, "DatasetWriter", FakeWriter)
    monkeypatch.setattr(tts_prepare, "SampleMaterializer", FakeMaterializer)
    monkeypatch.setattr(tts_prepare, "store_sample_count", lambda _path: 7)
    monkeypatch.setattr(
        tts_prepare,
        "validate_text_store",
        lambda path, _config: events.append(("validate", path)),
    )
    monkeypatch.setattr(
        tts_prepare,
        "is_ready_store",
        lambda path: Path(path) == text_store,
    )

    stage = tts_prepare.write_tts_store(config)

    assert stage["name"] == "tts-snapshot"
    assert stage["path"] == str(snapshot)
    assert stage["sample_count"] == 7
    details = cast(dict[str, Any], stage)
    gpu = cast(dict[str, Any], details["gpu"])
    assert cast(dict[str, Any], gpu["overall"])["reason"] == "disabled"
    sample_metrics = cast(dict[str, Any], details["sample_metrics"])
    assert cast(float, sample_metrics["snapshot_seconds"]) >= 0
    assert cast(float, sample_metrics["end_to_end_seconds"]) >= cast(
        float,
        sample_metrics["snapshot_seconds"],
    )
    assert events == [("validate", text_store), ("snapshot", snapshot, text_store)]


def test_write_tts_store_snapshot_only_preserves_failure_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    root = tmp_path / "wmt19_tts"
    snapshot = root / "snapshot" / "base"
    text_store = root / "work" / "base" / "text"
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(
            [
                "--root",
                str(root),
                "--snapshot-only",
                "--snapshot-store",
                str(snapshot),
            ]
        )
    )

    class SnapshotFailingMaterializer:
        def __init__(self, output_dir: Path, **_kwargs: Any) -> None:
            self.output_dir = output_dir

        def snapshot(self, *_args: Any, **_kwargs: Any) -> Path:
            raise RuntimeError("snapshot-only failed")

    monkeypatch.setattr(
        tts_prepare,
        "SampleMaterializer",
        SnapshotFailingMaterializer,
    )
    monkeypatch.setattr(tts_prepare, "validate_text_store", lambda *_args: None)
    monkeypatch.setattr(
        tts_prepare,
        "is_ready_store",
        lambda path: Path(path) == text_store,
    )

    with pytest.raises(RuntimeError, match="snapshot-only failed"):
        tts_prepare.write_tts_store(config)

    report = json.loads(
        (root / "reports" / "prepare_tts_failure.json").read_text(
            encoding="utf-8",
        )
    )
    assert report["error"] == {
        "type": "RuntimeError",
        "message": "snapshot-only failed",
    }
    assert report["gpu"]["overall"]["reason"] == "disabled"
    assert report["sample_metrics"]["snapshot_seconds"] >= 0
    assert report["sample_metrics"]["end_to_end_seconds"] >= report[
        "sample_metrics"
    ]["snapshot_seconds"]


def test_validate_text_store_rejects_mismatched_input_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    config = tts_prepare.config_from_args(
        tts_prepare.parse_args(["--root", str(tmp_path / "wmt19_tts")])
    )
    monkeypatch.setattr(
        tts_prepare,
        "read_store_manifest",
        lambda _path: SimpleNamespace(
            provenance={tts_prepare.INPUT_PROVENANCE_KEY: "other-input"},
        ),
    )

    with pytest.raises(ValueError, match="text store input mismatch"):
        tts_prepare.validate_text_store(tmp_path / "text", config)


def test_prepare_tts_config_rejects_non_positive_reference_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    args = tts_prepare.parse_args(
        [
            "--root",
            str(tmp_path / "wmt19_tts"),
            "--tts-reference-seconds",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="must be positive"):
        tts_prepare.config_from_args(args)


def test_limited_wmt19_samples_uses_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAnyDataset:
        @staticmethod
        def preset(*_args: Any, **_kwargs: Any) -> range:
            return range(10)

    monkeypatch.setattr(tts_prepare, "AnyDataset", FakeAnyDataset)

    samples = list(
        tts_prepare.limited_wmt19_samples(
            split="train",
            source_lang="zh",
            target_lang="en",
            offset=3,
            limit=4,
        )
    )

    assert samples == [3, 4, 5, 6]


def test_reference_audio_trims_source_reference() -> None:
    waveform = torch.arange(20).reshape(1, 20)
    item = AudioItem(views={AudioView.WAVEFORM: (waveform, 10)})

    reference = tts_prepare.reference_audio(item, 0.5)

    clipped, sample_rate = reference.views[AudioView.WAVEFORM]
    assert sample_rate == 10
    assert torch.equal(clipped, waveform[:, :5])
    assert reference.meta[tts_prepare.AudioMeta.DURATION] == 0.5


def test_moss_tts_sample_provider_generates_paired_sample() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = Role.TARGET
            self.calls: list[dict[str, Any]] = []

        def __call__(self, views: dict[Any, Any]) -> AudioItem:
            reference = views.get(AudioView.WAVEFORM)
            reference_samples = None
            if reference is not None:
                waveform, _sample_rate = reference
                reference_samples = int(torch.as_tensor(waveform).shape[-1])
            text = cast(str, views[TextView.TEXT])
            self.calls.append(
                {
                    "text": text,
                    "reference_role": self.reference_role,
                    "reference_samples": reference_samples,
                }
            )
            if text == "source":
                waveform = torch.arange(20).reshape(1, 20)
            else:
                waveform = torch.arange(10).reshape(1, 10)
            return AudioItem(views={AudioView.WAVEFORM: (waveform, 10)})

    fake = FakeProvider()
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, fake),
        reference_seconds=0.5,
        device="cuda:0",
    )
    sample: Sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
    }

    output = provider(sample)

    assert output[Role.SOURCE, Modality.TEXT] == sample[Role.SOURCE, Modality.TEXT]
    assert output[Role.TARGET, Modality.TEXT] == sample[Role.TARGET, Modality.TEXT]
    assert (Role.SOURCE, Modality.AUDIO) in output
    assert (Role.TARGET, Modality.AUDIO) in output
    assert fake.reference_role is Role.TARGET
    assert fake.calls == [
        {"text": "source", "reference_role": None, "reference_samples": None},
        {"text": "target", "reference_role": Role.SOURCE, "reference_samples": 5},
    ]


def test_moss_tts_sample_provider_keeps_batch_pairs_local() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None
            self.target_references: list[int] = []

        def __call__(self, views: dict[Any, Any]) -> AudioItem:
            text = cast(str, views[TextView.TEXT])
            if text.startswith("source-"):
                value = int(text.removeprefix("source-"))
                waveform = torch.full((1, 4), value)
                return AudioItem(views={AudioView.WAVEFORM: (waveform, 10)})
            reference_waveform, _sample_rate = views[AudioView.WAVEFORM]
            self.target_references.append(
                int(torch.as_tensor(reference_waveform)[0, 0].item())
            )
            return AudioItem(views={AudioView.WAVEFORM: (torch.zeros((1, 4)), 10)})

    fake = FakeProvider()
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, fake),
        reference_seconds=None,
        device="cuda:0",
    )
    samples: list[Sample] = [
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: "source-1"},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: "target-1"},
            ),
        },
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: "source-2"},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: "target-2"},
            ),
        },
    ]

    outputs = provider.call_batch(samples)

    assert len(outputs) == 2
    assert fake.target_references == [1, 2]


def test_moss_tts_batch_metrics_are_committed_only_after_batch_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None

        def __call__(self, views: dict[Any, Any]) -> AudioItem:
            text = cast(str, views[TextView.TEXT])
            if text == "source-2":
                raise RuntimeError("synthetic OOM")
            return AudioItem(
                views={AudioView.WAVEFORM: (torch.zeros((1, 4)), 10)},
            )

    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv(tts_prepare.TTS_METRICS_DIR_ENV, str(metrics_dir))
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, FailingProvider()),
        reference_seconds=None,
        device="cuda:0",
    )
    samples: list[Sample] = [
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"source-{index}"},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"target-{index}"},
            ),
        }
        for index in (1, 2)
    ]

    with pytest.raises(RuntimeError, match="synthetic OOM"):
        provider.call_batch(samples)

    assert not list(metrics_dir.glob("provider_*.jsonl"))
    assert provider.sample_index == 0
    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)
    failed_attempts = cast(dict[str, Any], summary["failed_sample_attempts"])
    assert failed_attempts["count"] == 1
    assert failed_attempts["phases"] == {"source": 1}
    failed_batches = cast(dict[str, Any], summary["failed_batch_attempts"])
    assert failed_batches["count"] == 1
    assert cast(dict[str, float], failed_batches["batch_size"])["mean"] == 2.0
    assert cast(dict[str, float], failed_batches["discarded_completed_samples"])[
        "mean"
    ] == 1.0


def test_moss_tts_target_failure_records_partial_generation_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingTargetProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None

        def __call__(self, views: dict[Any, Any]) -> AudioItem:
            text = cast(str, views[TextView.TEXT])
            if text == "target":
                raise RuntimeError("synthetic target OOM")
            return AudioItem(
                views={AudioView.WAVEFORM: (torch.zeros((1, 4)), 10)},
            )

    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv(tts_prepare.TTS_METRICS_DIR_ENV, str(metrics_dir))
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, FailingTargetProvider()),
        reference_seconds=None,
        device="cuda:0",
    )
    sample: Sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
    }

    with pytest.raises(RuntimeError, match="synthetic target OOM"):
        provider(sample)

    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)
    assert summary["sample_count"] == 0
    failed_attempts = cast(dict[str, Any], summary["failed_sample_attempts"])
    assert failed_attempts["count"] == 1
    assert failed_attempts["phases"] == {"target": 1}
    assert cast(dict[str, float], failed_attempts["completed_source_seconds"])[
        "count"
    ] == 1.0
    generation_window = cast(dict[str, float], summary["generation_window"])
    assert generation_window["wall_seconds"] > 0


def test_moss_tts_sample_provider_writes_efficiency_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None

        def __call__(self, views: dict[Any, Any]) -> AudioItem:
            text = cast(str, views[TextView.TEXT])
            value = 1 if text == "source" else 2
            waveform = torch.full((1, 5), value)
            return AudioItem(views={AudioView.WAVEFORM: (waveform, 10)})

    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv(tts_prepare.TTS_METRICS_DIR_ENV, str(metrics_dir))
    tts_prepare.write_tts_event("provider_load_started", {"device": "cuda:0"})
    tts_prepare.write_tts_event(
        "provider_loaded",
        {"device": "cuda:0", "seconds": 2.5},
    )
    provider = tts_prepare.MossTTSSampleProvider(
        provider=cast(Any, FakeProvider()),
        reference_seconds=0.2,
        device="cuda:0",
    )
    sample: Sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
    }

    provider(sample)
    tts_prepare.write_tts_event("materialization_completed", {})
    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)

    assert summary["available"] is True
    assert summary["sample_count"] == 1
    assert summary["sample_files"] == 1
    assert summary["event_files"] == 1
    assert summary["sample_devices"] == ["cuda:0"]
    provider_load = cast(dict[str, Any], summary["provider_load"])
    assert provider_load["started_count"] == 1
    assert provider_load["completed_count"] == 1
    assert provider_load["failed_count"] == 0
    assert cast(dict[str, float], provider_load["seconds"])["mean"] == 2.5
    assert cast(dict[str, float], summary["source_seconds"])["count"] == 1.0
    assert cast(dict[str, float], summary["target_seconds"])["count"] == 1.0
    assert cast(dict[str, float], summary["source_audio_duration_seconds"])[
        "mean"
    ] == 0.5
    assert cast(dict[str, float], summary["target_audio_duration_seconds"])[
        "mean"
    ] == 0.5
    assert summary["output_audio_seconds"] == 1.0
    assert cast(float, summary["synthesis_rtf"]) > 0
    assert cast(float, summary["sample_pairs_per_generation_second"]) > 0
    assert cast(float, summary["sample_pairs_per_materialization_second"]) > 0
    generation_window = cast(dict[str, float], summary["generation_window"])
    assert generation_window["wall_seconds"] > 0
    materialization_window = cast(
        dict[str, float],
        summary["materialization_window"],
    )
    assert materialization_window["wall_seconds"] >= generation_window["wall_seconds"]
    assert list(metrics_dir.glob("provider_cuda_0_*.jsonl"))


def test_tts_sample_metrics_does_not_count_provider_event_as_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv(tts_prepare.TTS_METRICS_DIR_ENV, str(metrics_dir))
    tts_prepare.write_tts_event("provider_load_started", {"device": "cuda:0"})
    tts_prepare.write_tts_event(
        "provider_loaded",
        {"device": "cuda:0", "seconds": 3.0},
    )

    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)

    assert summary["available"] is True
    assert summary["sample_count"] == 0
    assert summary["sample_files"] == 0
    assert summary["event_files"] == 1
    provider_load = cast(dict[str, Any], summary["provider_load"])
    assert provider_load["started_count"] == 1
    assert provider_load["completed_count"] == 1
    assert provider_load["failed_count"] == 0
    assert summary["derived_metrics_available"] is False
    assert "sample_pairs_per_generation_second" not in summary


def test_tts_event_best_effort_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_event(_event: str, _payload: dict[str, object]) -> None:
        raise OSError("metrics disk full")

    monkeypatch.setattr(tts_prepare, "write_tts_event", fail_event)

    tts_prepare.write_tts_event_best_effort("sample_failed", {})

    assert "metrics disk full" in capsys.readouterr().err


def test_moss_tts_factory_records_provider_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingProvider:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("load failed")

    model = tmp_path / "model"
    codec_model = tmp_path / "codec"
    model.mkdir()
    codec_model.mkdir()
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv(tts_prepare.TTS_METRICS_DIR_ENV, str(metrics_dir))
    monkeypatch.setattr(tts_prepare, "MossTTSProvider", FailingProvider)
    config = tts_prepare.MossTTSConfig(
        model=str(model),
        codec_model=str(codec_model),
        hf_home=tmp_path / "hf",
        local_files_only=True,
        trust_remote_code=True,
        dtype="auto",
        attn_implementation="sdpa",
        sample_rate=None,
        max_new_tokens=None,
        temperature=None,
        top_p=None,
        seed=None,
        do_sample=None,
    )

    with pytest.raises(RuntimeError, match="load failed"):
        tts_prepare.MossTTSFactory(config, reference_role=None)("cuda:0")

    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)
    provider_load = cast(dict[str, Any], summary["provider_load"])
    assert provider_load["started_count"] == 1
    assert provider_load["completed_count"] == 0
    assert provider_load["failed_count"] == 1
    assert cast(dict[str, float], provider_load["seconds"])["count"] == 1.0
    assert summary["sample_count"] == 0


def test_tts_sample_metrics_omit_rtf_when_audio_metrics_are_incomplete(
    tmp_path: Path,
) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    (metrics_dir / "provider_cuda_0.jsonl").write_text(
        json.dumps(
            {
                "device": "cuda:0",
                "started_at_unix": 10.0,
                "ended_at_unix": 20.0,
                "source_seconds": 4.0,
                "target_seconds": 6.0,
                "total_seconds": 10.0,
                "source_audio": {"duration_seconds": 5.0},
                "target_audio": {"has_waveform": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)

    assert summary["sample_count"] == 1
    assert summary["derived_metrics_available"] is False
    assert summary["derived_metrics_reason"] == "incomplete timing or waveform metrics"
    counts = cast(dict[str, int], summary["derived_metric_counts"])
    assert counts["target_audio_duration_seconds"] == 0
    assert "synthesis_rtf" not in summary


def test_tts_sample_metrics_uses_wall_window_for_parallel_samples(
    tmp_path: Path,
) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    rows = [
        {
            "device": "cuda:0",
            "started_at_unix": 10.0,
            "ended_at_unix": 20.0,
            "source_seconds": 4.0,
            "target_seconds": 6.0,
            "total_seconds": 10.0,
            "source_audio": {"duration_seconds": 5.0},
            "target_audio": {"duration_seconds": 5.0},
        },
        {
            "device": "cuda:1",
            "started_at_unix": 12.0,
            "ended_at_unix": 22.0,
            "source_seconds": 4.0,
            "target_seconds": 6.0,
            "total_seconds": 10.0,
            "source_audio": {"duration_seconds": 5.0},
            "target_audio": {"duration_seconds": 5.0},
        },
    ]
    for index, row in enumerate(rows):
        (metrics_dir / f"provider_cuda_{index}.jsonl").write_text(
            json.dumps(row) + "\n",
            encoding="utf-8",
        )
    (metrics_dir / "events_1.jsonl").write_text(
        json.dumps(
            {
                "event": "materialization_completed",
                "timestamp_unix": 22.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = tts_prepare.tts_sample_metrics_summary(metrics_dir)

    assert summary["sample_count"] == 2
    generation_window = cast(dict[str, float], summary["generation_window"])
    assert generation_window["wall_seconds"] == 12.0
    assert summary["sample_pairs_per_generation_second"] == pytest.approx(2.0 / 12.0)
    assert summary["sample_pairs_per_materialization_second"] == pytest.approx(2.0 / 12.0)
    assert summary["post_generation_materialization_seconds"] == 0.0
    assert summary["audio_seconds_per_generation_second"] == pytest.approx(20.0 / 12.0)
    assert summary["synthesis_rtf"] == 1.0
    assert summary["generation_wall_rtf"] == 0.6


def test_longcat_codec_view_parser_uses_batch_size() -> None:
    args = codec_prepare.parse_args(["longcat", "--batch-size", "8"])

    assert args.batch_size == 8


def test_longcat_codec_view_config_resolves_root(tmp_path: Path) -> None:
    args = codec_prepare.parse_args([
        "longcat",
        "--root",
        str(tmp_path / "wmt19_tts"),
        "--split",
        "dev",
        "--batch-size",
        "8",
    ])

    config = codec_prepare.config_from_args(args)

    assert config.root == tmp_path / "wmt19_tts"
    assert config.split == "dev"
    assert config.batch_size == 8
    assert codec_prepare.run_config(config)["longcat_store"] == str(
        tmp_path / "wmt19_tts" / "longcat"
    )


def test_dac_prepare_parser_uses_official_defaults() -> None:
    args = codec_prepare.parse_args(["dac"])

    assert args.devices == "auto"
    assert args.model_type == "44khz"
    assert args.model_bitrate == "8kbps"
    assert args.tag == "latest"
    assert args.n_quantizers is None
    assert args.local_files_only is False


def test_dac_prepare_parser_accepts_codec_configuration(tmp_path: Path) -> None:
    args = codec_prepare.parse_args(
        [
            "dac",
            "--dac-cache-dir",
            str(tmp_path),
            "--model-type",
            "24khz",
            "--model-bitrate",
            "8kbps",
            "--n-quantizers",
            "4",
            "--local-files-only",
        ]
    )

    assert args.dac_cache_dir == tmp_path
    assert args.model_type == "24khz"
    assert args.model_bitrate == "8kbps"
    assert args.n_quantizers == 4
    assert args.local_files_only is True


def test_stable_prepare_parser_uses_constrained_default() -> None:
    args = codec_prepare.parse_args(["stable"])
    config = codec_prepare.config_from_args(args)

    assert args.posthoc_bottleneck.value == "1x46656_400bps"
    assert codec_prepare.prepare_config(config)["posthoc_bottleneck"] is (
        args.posthoc_bottleneck
    )
    assert codec_prepare.run_config(config)["posthoc_bottleneck"] == (
        "1x46656_400bps"
    )


def test_stable_prepare_parser_accepts_supported_posthoc_preset() -> None:
    args = codec_prepare.parse_args(
        ["stable", "--posthoc-bottleneck", "4x729_1000bps"]
    )

    assert args.posthoc_bottleneck.value == "4x729_1000bps"


def test_stable_prepare_parser_rejects_native_codes() -> None:
    with pytest.raises(SystemExit):
        codec_prepare.parse_args(
            ["stable", "--posthoc-bottleneck", "native"]
        )


def test_codec_prepare_parser_requires_codec() -> None:
    with pytest.raises(SystemExit):
        codec_prepare.parse_args([])


def test_codec_prepare_parser_rejects_other_codec_options() -> None:
    with pytest.raises(SystemExit):
        codec_prepare.parse_args(["unicodec", "--model-type", "44khz"])


def test_unicodec_prepare_dispatches_codec_configuration(tmp_path: Path) -> None:
    args = codec_prepare.parse_args(
        ["unicodec", "--unicodec-cache-dir", str(tmp_path), "--bandwidth-id", "2"]
    )
    codec_config = codec_prepare.config_from_args(args)

    config = codec_prepare.prepare_config(codec_config)

    assert args.prepare is codec_prepare.prepare_unicodec
    assert codec_config.prepare is codec_prepare.prepare_unicodec
    assert config["cache_dir"] == tmp_path
    assert config["domain"] == "0"
    assert config["bandwidth_id"] == 2
    assert "unicodec_cache_dir" not in config


@pytest.mark.parametrize("option", ["--prefetch-factor", "--resume"])
def test_longcat_prepare_parser_rejects_compat_options(option: str) -> None:
    with pytest.raises(SystemExit):
        codec_prepare.parse_args(["longcat", option, "4"])


@pytest.mark.parametrize(
    "option",
    ["--longcat-batch-size", "--longcat-decoder", "--hf-endpoint"],
)
def test_longcat_prepare_parser_rejects_provider_options(option: str) -> None:
    with pytest.raises(SystemExit):
        codec_prepare.parse_args(["longcat", option, "value"])


def test_filter_uses_wmt19_tts_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_waveform(**kwargs: Any) -> FakeView:
        calls.append(kwargs)
        return FakeView([], calls[-1])

    monkeypatch.setattr(wmt19_store, "waveform", fake_waveform)
    root = tmp_path / "wmt19_tts"
    split = "train"
    factory = speech_filter.StoreFactory(root, split)

    assert factory() == []
    assert calls == [
        {
            "root": root,
            "split": split,
            "filter": None,
            "loaded": True,
        }
    ]


def test_filter_default_factory_uses_default_wmt19_tts_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_waveform(**kwargs: Any) -> FakeView:
        calls.append(kwargs)
        return FakeView([], calls[-1])

    monkeypatch.setattr(wmt19_store, "waveform", fake_waveform)
    factory = speech_filter.StoreFactory(None, "train")

    assert factory() == []
    assert calls == [{"split": "train", "filter": None, "loaded": True}]


def test_translation_filter_uses_wmt19_tts_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_waveform(**kwargs: Any) -> FakeView:
        calls.append(kwargs)
        return FakeView([], calls[-1])

    monkeypatch.setattr(wmt19_store, "waveform", fake_waveform)
    root = tmp_path / "wmt19_tts"
    split = "train"
    factory = translation_filter.StoreFactory(root, split)

    assert factory() == []
    assert calls == [
        {
            "root": root,
            "split": split,
            "filter": None,
            "loaded": True,
        }
    ]


def test_translation_filter_default_factory_uses_default_wmt19_tts_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_waveform(**kwargs: Any) -> FakeView:
        calls.append(kwargs)
        return FakeView([], calls[-1])

    monkeypatch.setattr(wmt19_store, "waveform", fake_waveform)
    factory = translation_filter.StoreFactory(None, "train")

    assert factory() == []
    assert calls == [{"split": "train", "filter": None, "loaded": True}]


def test_translation_filter_parser_defaults_to_accept_cpu() -> None:
    args = translation_filter.parse_args([])

    assert args.filter_device == "cpu"
    assert args.selected_labels == ["accept"]
    assert args.filter_rule_name == "wmt19_zh_en_translation_quality_rules_v1"


def test_translation_filter_parser_rejects_prefetch_factor_alias() -> None:
    with pytest.raises(SystemExit):
        translation_filter.parse_args(["--prefetch-factor", "4"])


def test_translation_filter_factory_builds_translation_predicate(tmp_path: Path) -> None:
    args = translation_filter.parse_args(["--root", str(tmp_path)])
    config = translation_filter.config_from_args(args)

    predicate = config.quality_factory()

    assert isinstance(predicate, translation_filter.TranslationQuality)


def test_speech_translation_filter_parser_defaults_to_translation_first() -> None:
    args = speech_translation_filter.parse_args([])

    assert args.order == (
        speech_translation_filter.Stage.TRANSLATION,
        speech_translation_filter.Stage.SPEECH,
    )
    assert args.translation_labels == ["accept"]
    assert args.translation_rule_name == "wmt19_zh_en_translation_quality_rules_v1"
    assert args.max_duration_seconds is None


def test_speech_filter_parser_preserves_legacy_duration_default() -> None:
    args = speech_filter.parse_args([])

    assert args.max_duration_seconds is None
    assert args.filter_rule_name == speech_filter.DEFAULT_RULE_NAME


def test_speech_translation_filter_parser_rejects_prefetch_factor_alias() -> None:
    with pytest.raises(SystemExit):
        speech_translation_filter.parse_args(["--translation-prefetch-factor", "4"])


def test_prepare_is_ready_store_exposes_broken_ready_store(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    (store / ".ready").write_text("ready\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        tts_prepare.is_ready_store(store)
