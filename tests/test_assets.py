from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from anydataset.store import MaterializationStatus

from zhuyin.assets import (
    MaterializedAssetCatalog,
    MaterializedAssetDeclaration,
    builtin_materialized_asset_catalog,
)


@dataclass(frozen=True)
class _Resource:
    value: MaterializationStatus
    events: list[str] | None = None

    def load(self) -> object:
        if self.events is not None:
            self.events.append("load")
        raise AssertionError("status must not load the resource")

    def status(self) -> MaterializationStatus:
        if self.events is not None:
            self.events.append("status")
        return self.value


def test_catalog_returns_raw_materialization_status_without_loading(tmp_path: Path) -> None:
    events: list[str] = []
    expected = MaterializationStatus(
        output_dir=tmp_path / "translation",
        expected_samples=20,
        completed_samples=12,
        sealed=False,
    )

    def resource(*, split: str, source: str, target: str) -> _Resource:
        events.append("factory")
        assert (split, source, target) == ("train", "zh", "en")
        return _Resource(expected, events)

    declaration = MaterializedAssetDeclaration.create(
        "datasets/wmt19/translation",
        variants=({"target": "en", "split": "train", "source": "zh"},),
        factory=resource,
    )
    registered = MaterializedAssetCatalog.assemble((declaration,)).assets()[0]

    assert registered.parameters == (
        ("split", "train"),
        ("source", "zh"),
        ("target", "en"),
    )
    assert registered.status() is expected
    assert events == ["factory", "status"]


def test_catalog_canonicalizes_reordered_variants_and_rejects_duplicates() -> None:
    def resource(*, split: str, source: str, target: str) -> _Resource:
        raise AssertionError((split, source, target))

    declaration = MaterializedAssetDeclaration.create(
        "datasets/wmt19/translation",
        variants=(
            {"split": "train", "source": "zh", "target": "en"},
            {"target": "en", "source": "zh", "split": "train"},
        ),
        factory=resource,
    )

    assert declaration.variants[0] == declaration.variants[1]
    with pytest.raises(ValueError, match="duplicate asset instance"):
        MaterializedAssetCatalog.assemble((declaration,))


def test_catalog_rejects_inconsistent_family_schema() -> None:
    def complete(*, split: str, source: str, target: str) -> _Resource:
        raise AssertionError((split, source, target))

    def partial(*, split: str, source: str, target: str = "en") -> _Resource:
        raise AssertionError((split, source, target))

    declarations = (
        MaterializedAssetDeclaration.create(
            "datasets/wmt19/translation",
            variants=({"split": "train", "source": "zh", "target": "en"},),
            factory=complete,
        ),
        MaterializedAssetDeclaration.create(
            "datasets/wmt19/translation",
            variants=({"split": "train", "source": "en"},),
            factory=partial,
        ),
    )

    with pytest.raises(ValueError, match="must use exactly the parameters"):
        MaterializedAssetCatalog.assemble(declarations)


@pytest.mark.parametrize(
    "family",
    (
        "",
        "/datasets/wmt19",
        "datasets/wmt19/",
        "datasets//wmt19",
        "datasets/wmt.19",
        "datasets/WMT19",
        "datasets/wmt 19",
    ),
)
def test_declaration_rejects_malformed_family(family: str) -> None:
    def resource(*, split: str) -> _Resource:
        raise AssertionError(split)

    with pytest.raises(ValueError, match="invalid asset family"):
        MaterializedAssetDeclaration.create(
            family,
            variants=({"split": "train"},),
            factory=resource,
        )


@pytest.mark.parametrize("value", (float("inf"), float("-inf"), float("nan")))
def test_declaration_rejects_non_finite_parameters(value: float) -> None:
    def resource(*, threshold: float) -> _Resource:
        raise AssertionError(threshold)

    with pytest.raises(ValueError, match="must be finite"):
        MaterializedAssetDeclaration.create(
            "datasets/example",
            variants=({"threshold": value},),
            factory=resource,
        )


def test_declaration_rejects_non_json_scalar_parameters() -> None:
    def resource(*, values: object) -> _Resource:
        raise AssertionError(values)

    with pytest.raises(TypeError, match="must be a JSON scalar"):
        MaterializedAssetDeclaration.create(
            "datasets/example",
            variants=({"values": (1, 2)},),  # type: ignore[dict-item]
            factory=resource,
        )


def test_builtin_catalog_has_fixed_declaration_order() -> None:
    assets = builtin_materialized_asset_catalog().assets()

    assert tuple(asset.family for asset in assets) == (
        "datasets/wmt19/translation",
        "datasets/wmt19/translation",
        "datasets/wmt19/translation/speech",
        "datasets/wmt19/translation/speech",
    )
    assert tuple(dict(asset.parameters) for asset in assets) == (
        {"split": "train", "source": "zh", "target": "en"},
        {"split": "train", "source": "en", "target": "zh"},
        {"split": "train", "source": "zh", "target": "en"},
        {"split": "train", "source": "en", "target": "zh"},
    )
    assert all("Collection" not in asset.entry for asset in assets)
    assert all("translation_speech_dataset" not in asset.entry for asset in assets)


def test_builtin_catalog_is_complete_in_fresh_process_regardless_of_import_order() -> None:
    root = Path(__file__).resolve().parents[1]
    pythonpath = os.pathsep.join(
        (
            str(root / "src"),
            str(root.parent / "third_party/anydataset/src"),
            str(root.parent / "third_party/anytrain/src"),
        )
    )
    expression = (
        "from zhuyin.assets import builtin_materialized_asset_catalog as catalog;"
        "import json;"
        "print(json.dumps([(asset.family, asset.parameters) "
        "for asset in catalog().assets()]))"
    )
    import_first = (
        "import zhuyin.datasets.wmt19.translation_speech;"
        "import zhuyin.datasets.wmt19.translation;" + expression
    )
    environment = {**os.environ, "PYTHONPATH": pythonpath}

    plain = subprocess.run(
        (sys.executable, "-c", expression),
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    reordered = subprocess.run(
        (sys.executable, "-c", import_first),
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(plain.stdout) == json.loads(reordered.stdout)
    assert len(json.loads(plain.stdout)) == 4
