from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import cast

import pytest
from anydataset.dataset import DatasetUniverse, MapStyleABC
from anydataset.store import MaterializedViewAccess, ViewMaterializationOptions
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

from zhuyin import env
from zhuyin.datasets import streaming_s2tt as module
from zhuyin.datasets.streaming_s2tt import ProviderFactory, StreamingS2TT, target_item


def _text(sample: Sample) -> TextItem:
    return cast("TextItem", sample[Role.TARGET, Modality.TEXT])


class _Source(MapStyleABC):
    def __init__(self) -> None:
        self._rows = ("source-0", "source-1")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: json.dumps({"sample_id": self._rows[index]})},
                meta={TextMeta.LANG: Lang.EN},
            )
        }

    def sample_id(self, index: int) -> str:
        return self._rows[index]


class _BatchSource(_Source):
    def __init__(self) -> None:
        super().__init__()
        self._rows = tuple(f"source-{index}" for index in range(4))


class _Provider:
    output = TextView.TEXT

    def __call__(self, sample: Sample) -> Sample:
        source = cast("TextItem", sample[Role.SOURCE, Modality.TEXT]).text()
        value = json.loads(source)
        return {
            (Role.TARGET, Modality.TEXT): target_item(
                json.dumps({"task": "S2TT_STREAMING", **value}),
                Lang.ZH,
            )
        }


class _ProviderFactory:
    def __call__(self, _device: str) -> _Provider:
        return _Provider()


class _BatchProvider:
    output = TextView.TEXT
    batch_only = True

    def __call__(self, _sample: Sample) -> Sample:
        raise AssertionError("batch provider must not be called one sample at a time")

    def call_batch(self, samples: tuple[Sample, ...]) -> tuple[Sample, ...]:
        batch_size = len(samples)
        return tuple(
            {
                (Role.TARGET, Modality.TEXT): target_item(
                    json.dumps(
                        {
                            "task": "S2TT_STREAMING",
                            "sample_id": json.loads(
                                cast("TextItem", sample[Role.SOURCE, Modality.TEXT]).text()
                            )[
                                "sample_id"
                            ],
                            "batch_size": batch_size,
                        }
                    ),
                    Lang.ZH,
                )
            }
            for sample in samples
        )


class _BatchProviderFactory:
    def __call__(self, _device: str) -> _BatchProvider:
        return _BatchProvider()


def test_alignment_eligibility_predicate_keeps_rejects_readable() -> None:
    sample = {
        (Role.TARGET, Modality.TEXT): target_item(
            json.dumps(
                {
                    "artifact_type": "s2tt-clause-alignment-reject-v1",
                    "training_eligible": False,
                    "rejection": {"reason": "zero_duration_separator_end"},
                }
            )
        )
    }

    rejected = module._AlignmentEligibilityPredicate(False)(sample)
    eligible = module._AlignmentEligibilityPredicate(True)(sample)

    assert rejected.label == "accept"
    assert rejected.metrics["reason"] == "zero_duration_separator_end"
    assert eligible.label == "reject"


def _resource(root: Path) -> StreamingS2TT:
    return StreamingS2TT(
        source_factory=_Source,
        source_id="fixture",
        root=root,
    )


def test_streaming_s2tt_forwards_identity_ignore_keys_to_the_binding(tmp_path: Path) -> None:
    resource = StreamingS2TT(
        source_factory=_Source,
        source_id="fixture",
        root=tmp_path / "targets",
        identity_ignore_keys=frozenset({"input_id"}),
    )

    assert resource._binding(MaterializedViewAccess.READ).identity_ignore_keys == frozenset(
        {"input_id"}
    )
    assert (
        _resource(tmp_path / "targets")._binding(MaterializedViewAccess.READ).identity_ignore_keys
        == frozenset()
    )
    with pytest.raises(TypeError, match="identity_ignore_keys"):
        StreamingS2TT(
            source_factory=_Source,
            source_id="fixture",
            identity_ignore_keys={"x"},  # type: ignore[arg-type]
        )


def test_streaming_s2tt_materializes_and_reads_committed_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    resource = _resource(tmp_path / "targets")

    assert resource._binding(MaterializedViewAccess.READ).staging_dir == (
        env.asset_root("s2tt/streaming/staging") / "fixture" / "train"
    )

    status = resource.produce(_ProviderFactory(), options=None)

    assert status.completed_samples == 2
    assert status.sealed is True
    # Materialized metadata is shared with the development checkout; it must
    # not fall back to AnyDataset's private owner-only 0600 mode.
    assert stat.S_IMODE((tmp_path / "targets" / "catalog.json").stat().st_mode) & 0o044
    metadata = tuple(
        path
        for name in ("dataset.json", "payload-groups.json")
        for path in (tmp_path / "targets").rglob(name)
    )
    assert metadata
    assert all(stat.S_IMODE(path.stat().st_mode) & 0o044 for path in metadata)
    reader = cast("DatasetUniverse", resource.load())
    try:
        assert len(reader) == 2
        sample = reader[1]
        assert _text(sample).text().startswith('{"task": "S2TT_STREAMING"')
    finally:
        reader.close()
    live_reader = cast(
        "DatasetUniverse", resource.open_live(timeout=0.0, poll_interval=0.01)
    )
    try:
        assert len(live_reader) == 2
        assert live_reader.sealed is True
    finally:
        live_reader.close()


def test_streaming_s2tt_start_runs_provider_in_background_process(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    resource = StreamingS2TT(
        source_factory=_Source,
        source_id="fixture-live",
        root=tmp_path / "targets",
    )

    handle = resource.start(_ProviderFactory(), max_new_samples=1)
    status = handle.wait(timeout=30.0)

    assert status.completed_samples == 1
    assert resource.status().completed_samples == 1


def test_streaming_s2tt_batch_provider_publishes_prefix_readable_by_open_live(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    resource = StreamingS2TT(
        source_factory=_BatchSource,
        source_id="fixture-batch-live",
        root=tmp_path / "targets",
    )
    options = ViewMaterializationOptions(
        batch_size=2,
        fragment_samples=2,
        num_workers=0,
        write_workers=1,
    )

    handle = resource.start(
        cast("ProviderFactory", _BatchProviderFactory()),
        max_new_samples=4,
        options=options,
    )
    live_reader = cast(
        "DatasetUniverse", resource.open_live(timeout=30.0, poll_interval=0.01)
    )
    try:
        live_reader.wait_until(2, timeout=30.0)
        assert len(live_reader) >= 2
        first = json.loads(_text(live_reader[0]).text())
        assert first["batch_size"] == 2

        status = handle.wait(timeout=30.0)
        assert status.completed_samples == 4
        live_reader.wait_until(4, timeout=30.0)
        assert len(live_reader) == 4
        assert all(
            json.loads(_text(live_reader[index]).text())["batch_size"] == 2
            for index in range(4)
        )
    finally:
        live_reader.close()
