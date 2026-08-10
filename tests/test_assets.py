from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from anydataset.store import MaterializationStatus

from zhuyin.assets import AssetRegistry


@dataclass(frozen=True)
class _Resource:
    value: MaterializationStatus

    def load(self) -> object:
        return object()

    def status(self) -> MaterializationStatus:
        return self.value


@pytest.mark.parametrize(
    ("completed", "sealed", "state"),
    ((0, False, "empty"), (12, False, "generating"), (20, True, "completed")),
)
def test_registry_infers_state_from_materialization_status(
    tmp_path: Path,
    completed: int,
    sealed: bool,
    state: str,
) -> None:
    registry = AssetRegistry()

    def resource(*, split: str, source: str, target: str) -> _Resource:
        assert (split, source, target) == ("train", "zh", "en")
        return _Resource(
            MaterializationStatus(
                output_dir=tmp_path / "translation",
                expected_samples=20,
                completed_samples=completed,
                sealed=sealed,
            )
        )

    registry.register(
        "datasets/wmt19/translation",
        ({"split": "train", "source": "zh", "target": "en"},),
        resource,
    )

    registered = registry.assets()[0]
    observation = registered.observe()
    assert dict(registered.parameters) == {
        "split": "train",
        "source": "zh",
        "target": "en",
    }
    assert observation.state == state
    assert observation.completed_samples == completed
    assert observation.expected_samples == 20
    assert observation.sealed is sealed


def test_registry_rejects_inconsistent_and_duplicate_variants() -> None:
    registry = AssetRegistry()

    def resource(*, split: str, source: str, target: str) -> _Resource:
        raise AssertionError((split, source, target))

    with pytest.raises(ValueError, match="parameters"):
        registry.register(
            "datasets/wmt19/translation",
            (
                {"split": "train", "source": "zh", "target": "en"},
                {"split": "train", "target": "zh"},
            ),
            resource,
        )

    registry.register(
        "datasets/wmt19/translation",
        ({"split": "train", "source": "zh", "target": "en"},),
        resource,
    )
    with pytest.raises(ValueError, match="duplicate asset instance"):
        registry.register(
            "datasets/wmt19/translation",
            ({"split": "train", "source": "zh", "target": "en"},),
            resource,
        )


def test_wmt19_read_modules_register_only_atomic_resources() -> None:
    from zhuyin.assets import registered_assets
    from zhuyin.datasets import wmt19 as _wmt19

    del _wmt19
    assets = registered_assets()

    assert tuple(asset.family for asset in assets) == (
        "datasets/wmt19/translation",
        "datasets/wmt19/translation",
        "datasets/wmt19/translation_speech",
        "datasets/wmt19/translation_speech",
    )
    assert all("Collection" not in asset.entry for asset in assets)
    assert all("translation_speech_dataset" not in asset.entry for asset in assets)
