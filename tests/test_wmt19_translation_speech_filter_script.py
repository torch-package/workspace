from __future__ import annotations

from pathlib import Path

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.types import Sample

from scripts.wmt19 import translation_speech_filter as script
from zhuyin.datasets.wmt19 import translations

# pyright: reportPrivateUsage=false


def test_parse_args_accepts_resource_default_cycle_v1_root() -> None:
    defaults = script.parse_args(["status"])
    args = script.parse_args(
        [
            "status",
            "--root",
            "/data/speech",
            "--branch",
            "zh-en",
            "--samples",
            "32",
        ]
    )

    assert defaults.root is None
    assert args.root == Path("/data/speech")
    assert args.branch == "zh-en"
    assert args.samples == 32


def test_parse_args_uses_profiled_filter_defaults() -> None:
    args = script.parse_args(["audit", "--root", "/data/speech"])

    assert args.batch_size == 16
    assert args.num_workers == 1
    assert args.prefetch_factor is None


def test_cycle_v1_reader_matches_published_zh_en_input_identity(tmp_path: Path) -> None:
    source = translations(
        root=tmp_path / "translation",
        filter=None,
    ).language("en")
    speech = script._CycleV1Speech(source=source, root=tmp_path / "speech")

    assert speech._dataset_id() == "wmt19-qwen-translation-speech-v1"
    assert speech._input_id() == (
        "wmt19-translation-speech-v1:"
        "e202cc195c3ebb5017cc42e7aef6b3abc1835aff0ac3459ce4f286571f02c68c"
    )


def test_speech_filter_rule_has_pinned_identity() -> None:
    first = script.speech_filter_rule()
    second = script.speech_filter_rule()

    assert first == second
    assert first.name == script.SPEECH_FILTER_NAME
    assert first.rule_id == script.SPEECH_FILTER_RULE_ID
    assert first.version == script.SPEECH_FILTER_VERSION
    assert first.content_id is not None


def test_translation_decisions_bind_generated_translation_branch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = translations(
        root=tmp_path / "translation",
        filter=None,
    ).language("en")
    captured: dict[str, object] = {}
    expected = object()

    class _Rule:
        def bind(self, **kwargs: object) -> object:
            captured.update(kwargs)
            return expected

    def filter_rule(_revision: object) -> _Rule:
        return _Rule()

    monkeypatch.setattr(script.wmt19, "filter_rule", filter_rule)

    result = script._translation_decisions(source)

    assert result is expected
    factory = captured["dataset_factory"]
    assert isinstance(factory, script._TranslationBranchFactory)
    assert factory.source is source
    assert captured["labels"] == script.wmt19.DEFAULT_FILTER_LABEL
    assert captured["metrics"] is True
    assert captured["max_new_samples"] == script.TRANSLATION_DECISION_SAMPLES


def test_audit_input_identity_includes_branch_and_sample_limit(tmp_path: Path) -> None:
    def factory(branch: str, samples: int) -> script.SpeechDatasetFactory:
        return script.SpeechDatasetFactory(
            branch=branch,
            translation_root=tmp_path / "translation",
            translation_staging_dir=None,
            speech_root=tmp_path / "speech",
            split="train",
            samples=samples,
        )

    zh_en = factory("zh-en", 1_000)
    en_zh = factory("en-zh", 1_000)
    shorter = factory("zh-en", 100)

    assert zh_en.input_id != en_zh.input_id
    assert zh_en.input_id != shorter.input_id


def test_prefix_dataset_requires_the_requested_sample_count() -> None:
    dataset = _Dataset(3)

    with pytest.raises(
        RuntimeError,
        match="requested 4 samples, but only 3 are available",
    ):
        script._PrefixDataset(dataset, 4)

    assert dataset.closed is True


def test_prefix_dataset_keeps_the_exact_requested_prefix() -> None:
    dataset = script._PrefixDataset(_Dataset(5), 3)

    try:
        assert len(dataset) == 3
        assert dataset.sample_id(2) == "sample-2"
        with pytest.raises(IndexError):
            dataset[3]
    finally:
        dataset.close()


class _Dataset(MapStyleABC):
    def __init__(self, samples: int) -> None:
        self.samples = samples
        self.closed = False

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        return {}

    def sample_id(self, index: int) -> str:
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        return f"sample-{index}"

    def close(self) -> None:
        self.closed = True
