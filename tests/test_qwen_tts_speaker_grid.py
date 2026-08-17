from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.store import MaterializationStatus
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

from scripts.wmt19.qwen_tts import speaker_grid as script
from zhuyin.datasets.wmt19 import _qwen_tts_resource as resource


def _sample(source: str, target: str) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


class _Source(MapStyleABC):
    def __init__(self, indices: tuple[int, ...] = (3, 11, 29)) -> None:
        self.indices = indices
        self.samples = tuple(_sample(f"s{index}", f"t{index}") for index in indices)
        self.close_calls = 0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]

    def global_index(self, index: int) -> int:
        return self.indices[index]

    def sample_id(self, index: int) -> str:
        return f"wmt19-{self.indices[index]}"

    def close(self) -> None:
        self.close_calls += 1


def test_speaker_grid_task_orders_roles_then_speakers() -> None:
    roles = (Role.SOURCE, Role.TARGET)
    speakers = ("vivian", "ryan")

    tasks = [
        script.speaker_grid_task(index, roles=roles, speaker_ids=speakers) for index in range(8)
    ]

    assert [(task.source_position, task.role, task.speaker_id) for task in tasks] == [
        (0, Role.SOURCE, "vivian"),
        (0, Role.SOURCE, "ryan"),
        (0, Role.TARGET, "vivian"),
        (0, Role.TARGET, "ryan"),
        (1, Role.SOURCE, "vivian"),
        (1, Role.SOURCE, "ryan"),
        (1, Role.TARGET, "vivian"),
        (1, Role.TARGET, "ryan"),
    ]


def test_speaker_grid_dataset_projects_frozen_source_identity() -> None:
    source = _Source()
    dataset = script.SpeakerGridDataset(
        source,
        split="train",
        source_filter=script.wmt19.Filter.DEFAULT,
        offset=1,
        limit=2,
        roles=(Role.SOURCE, Role.TARGET),
        speaker_ids=("vivian", "ryan"),
    )

    first = cast(TextItem, dataset[0][Role.DEFAULT, Modality.TEXT])
    third = cast(TextItem, dataset[2][Role.DEFAULT, Modality.TEXT])
    last = cast(TextItem, dataset[7][Role.DEFAULT, Modality.TEXT])

    assert dataset.source_rows == (
        script.SourceRow(11, "wmt19-11"),
        script.SourceRow(29, "wmt19-29"),
    )
    assert first.text() == "s11"
    assert first.views[TextView.SPEAKERS] == "vivian"
    assert first.meta[TextMeta.SOURCE_INDEX] == 11
    assert first.meta[TextMeta.LANG] is Lang.ZH
    assert third.text() == "t11"
    assert third.meta[TextMeta.LANG] is Lang.EN
    assert last.text() == "t29"
    assert dataset.sample_id(7) == "wmt19-29:target:ryan"

    dataset.close()
    dataset.close()
    assert source.close_calls == 1


def test_input_identity_binds_ordered_source_rows_and_grid_axes() -> None:
    first = script.SpeakerGridDataset(
        _Source(),
        split="train",
        source_filter=script.wmt19.Filter.DEFAULT,
        offset=0,
        limit=2,
        roles=(Role.SOURCE,),
        speaker_ids=("vivian",),
    )
    repeated = script.SpeakerGridDataset(
        _Source(),
        split="train",
        source_filter=script.wmt19.Filter.DEFAULT,
        offset=0,
        limit=2,
        roles=(Role.SOURCE,),
        speaker_ids=("vivian",),
    )
    changed = script.SpeakerGridDataset(
        _Source((11, 3, 29)),
        split="train",
        source_filter=script.wmt19.Filter.DEFAULT,
        offset=0,
        limit=2,
        roles=(Role.SOURCE,),
        speaker_ids=("vivian",),
    )

    assert script.speaker_grid_input_id(first) == script.speaker_grid_input_id(repeated)
    assert script.speaker_grid_input_id(first) != script.speaker_grid_input_id(changed)
    first.close()
    repeated.close()
    changed.close()


def test_speaker_grid_dataset_rejects_empty_source_selection() -> None:
    source = _Source(())

    with pytest.raises(ValueError, match="source selection is empty"):
        script.SpeakerGridDataset(
            source,
            split="train",
            source_filter=script.wmt19.Filter.DEFAULT,
            offset=0,
            limit=1,
            roles=(Role.SOURCE,),
            speaker_ids=("vivian",),
        )


def test_status_does_not_construct_provider(tmp_path: Path, monkeypatch) -> None:
    source = _Source((3,))
    factory = None

    class FakeBinding:
        def status(self, _options) -> MaterializationStatus:
            assert factory is not None
            dataset = factory()
            try:
                assert len(dataset) == 4
            finally:
                dataset.close()
            return MaterializationStatus(tmp_path / "grid", 4, 0, False)

    def binding(_config, dataset_factory, *, access, provider_factory=None):
        nonlocal factory
        assert access is script.MaterializedViewAccess.READ
        assert provider_factory is None
        factory = dataset_factory
        return FakeBinding()

    monkeypatch.setattr(script, "_binding", binding)
    monkeypatch.setattr(script.WMT19TextFactory, "__call__", lambda _self: source)
    monkeypatch.setattr(
        script,
        "resolve_devices",
        lambda *_args, **_kwargs: pytest.fail("status must not resolve devices"),
    )
    config = _config(tmp_path / "grid", command="status")

    summary = script.run(config)

    status = cast(dict[str, Any], summary["status"])
    assert status["completed_samples"] == 0
    assert source.close_calls == 1


def test_produce_uses_new_identity_and_publishes_snapshot_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = _Source((11,))
    captured: dict[str, Any] = {}

    class FakeBinding:
        def produce(self, options, **kwargs: Any) -> MaterializationStatus:
            captured["options"] = options
            captured.update(kwargs)
            return MaterializationStatus(tmp_path / "grid", 4, 4, True)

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
        return ("cuda:0", "cuda:1")

    def binding(_config, dataset_factory, *, access, provider_factory=None):
        assert access is script.MaterializedViewAccess.WRITE
        captured["provider_factory"] = provider_factory
        dataset = dataset_factory()
        try:
            assert len(dataset) == 4
        finally:
            dataset.close()
        return FakeBinding()

    monkeypatch.setattr(script, "_binding", binding)
    monkeypatch.setattr(script.WMT19TextFactory, "__call__", lambda _self: source)
    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "qwen_speech_provider", AlternateFactory)
    config = _config(tmp_path / "grid", command="produce")

    summary = script.run(config)

    assert script.PROVIDER_ID.startswith("qwen-tts-speaker-grid-opus-v2:")
    assert script.PROVIDER_ID != script.LEGACY_PROVIDER_ID
    assert device_calls == ["auto"]
    assert captured["device"] == ("cuda:0", "cuda:1")
    assert captured["provider_factory"].provider_id == script.PROVIDER_ID
    assert captured["provider_factory"].speaker_ids == config.speaker_ids
    status = cast(dict[str, Any], summary["status"])
    assert status["sealed"] is True
    entries = [
        json.loads(line)
        for line in resource.speaker_grid_manifest_path(config.output_dir)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(entries) == 4
    assert entries[0] == {
        "flat_index": 0,
        "role": "source",
        "sample_id": "wmt19-11",
        "source_index": 11,
        "speaker_id": "vivian",
    }
    manifest = json.loads(
        resource.speaker_grid_summary_manifest_path(config.output_dir).read_text(encoding="utf-8")
    )
    assert manifest["provider_id"] == script.PROVIDER_ID
    assert manifest["flat_sample_count"] == 4
    manifest_payload = resource.speaker_grid_manifest_path(config.output_dir).read_bytes()
    assert manifest["manifest_sha256"] == hashlib.sha256(manifest_payload).hexdigest()
    assert source.close_calls == 1


def test_legacy_ready_store_is_explicitly_read_only(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "legacy"
    root.mkdir()
    fake = SimpleNamespace(provenance={"provider_id": script.LEGACY_PROVIDER_ID})
    monkeypatch.setattr(
        script,
        "inspect_store",
        lambda *_args, **_kwargs: fake,
    )

    with pytest.raises(RuntimeError, match="read-only"):
        script._reject_legacy_produce(root)



def test_incomplete_store_does_not_trigger_legacy_rejection(
    tmp_path: Path,
) -> None:
    root = tmp_path / "partial"
    root.mkdir()

    script._reject_legacy_produce(root)


def test_invalid_ready_store_error_is_not_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "invalid"
    root.mkdir()
    monkeypatch.setattr(
        script,
        "inspect_store",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("sample manifest row count does not match")
        ),
    )

    with pytest.raises(ValueError, match="sample manifest row count"):
        script._reject_legacy_produce(root)


def test_status_cli_has_no_execution_options(tmp_path: Path) -> None:
    args = script.parse_args(["status", "--output-dir", str(tmp_path / "grid")])

    assert args.command == "status"
    assert not hasattr(args, "device")
    assert not hasattr(args, "batch_size")
    with pytest.raises(SystemExit):
        script.parse_args(["status", "--output-dir", str(tmp_path / "grid"), "--device", "cpu"])


def test_produce_defaults_and_zero_worker_prefetch(tmp_path: Path) -> None:
    args = script.parse_args(
        [
            "produce",
            "--output-dir",
            str(tmp_path / "grid"),
            "--num-workers",
            "0",
            "--write-workers",
            "0",
        ]
    )
    config = script.config_from_args(args)

    assert config.roles == (Role.SOURCE, Role.TARGET)
    assert config.speaker_ids == ("vivian", "ryan")
    assert config.source_filter is script.wmt19.Filter.DEFAULT
    assert config.devices == "auto"
    assert config.prefetch_factor is None
    assert config.write_prefetch is None


def test_default_output_uses_versioned_full_contract_variant(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(resource, "datasets_home", lambda: tmp_path / "datasets")
    first = script.config_from_args(script.parse_args(["status"]))
    changed = script.config_from_args(script.parse_args(["status", "--speaker-id", "vivian"]))

    assert first.output_dir.parent == (tmp_path / "datasets/wmt19/qwen_tts/speaker_grid/waveform")
    assert first.output_dir.name.startswith("train_0_10000_v2_")
    assert changed.output_dir != first.output_dir
    assert first.output_dir.name != resource.SPEAKER_GRID_DEFAULT_VARIANT


def test_waveform_job_preserves_root_override_and_real_entry() -> None:
    job = Path("jobs/wmt19/qwen_tts/speaker_grid/waveform.sh")
    content = job.read_text(encoding="utf-8")

    assert job.stat().st_mode & 0o111
    assert 'arguments+=(--output-dir "$QWEN_TTS_SPEAKER_GRID_ROOT")' in content
    assert "-m scripts.wmt19.qwen_tts.speaker_grid produce" in content
    assert '"$@"' in content


def test_status_can_select_raw_source(tmp_path: Path) -> None:
    config = script.config_from_args(
        script.parse_args(["status", "--output-dir", str(tmp_path / "grid"), "--raw-source"])
    )

    assert config.source_filter is None


def _config(
    output_dir: Path,
    *,
    command: str,
) -> script.SpeakerGridConfig:
    return script.SpeakerGridConfig(
        command=cast(Any, command),
        output_dir=output_dir,
        split="train",
        source_filter=script.wmt19.Filter.DEFAULT,
        offset=0,
        limit=1,
        roles=(Role.SOURCE, Role.TARGET),
        speaker_ids=("vivian", "ryan"),
    )
