from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from anydataset import AnyDataset
from anydataset.types import AudioItem, AudioMeta, Modality, Role

from zhuyin import _locations
from zhuyin.datasets.common_voice import CommonVoice, dataset_root
from zhuyin.datasets.speech_quality import (
    SPEECH_FILTER_LABELS,
    SPEECH_FILTER_METRICS,
    SpeechQualityProfile,
    profile_payload,
    speech_quality_pipeline,
    speech_quality_rule,
)
from zhuyin.env import context


def test_common_voice_builds_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "cv-corpus-24.0-2025-12-05" / "en"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    dataset = cast(AnyDataset, CommonVoice(root=tmp_path).load())

    assert dataset.spec.path == str(corpus.parent)
    assert dataset.spec.split == "train"
    assert dataset.spec.version == "24.0-2025-12-05"
    assert dataset.spec.load_options["subdirs"] == ("en",)


def test_common_voice_accepts_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "cv-corpus-24.0-2025-12-05" / "en"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "dev.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    dataset = cast(AnyDataset, CommonVoice(root=tmp_path, split="dev").load())

    assert dataset.spec.path == str(corpus.parent)
    assert dataset.spec.split == "dev"
    assert dataset.spec.load_options["subdirs"] == ("en",)


def test_common_voice_preserves_root_split_positional_order(tmp_path: Path) -> None:
    source = CommonVoice(tmp_path, "dev")

    assert source.root == tmp_path
    assert source.split == "dev"
    assert source.language == "en"


def test_dataset_root_prefers_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATIC_HOME", "/env/static")

    assert dataset_root(tmp_path) == tmp_path


def test_common_voice_selects_one_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tmp_path / "cv-corpus-24.0-2025-12-05" / "zh-CN"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    dataset = cast(
        AnyDataset,
        CommonVoice(root=corpus, language="zh-CN").load(),
    )

    assert dataset.spec.path == str(corpus.parent)
    assert dataset.spec.version == "24.0-2025-12-05"
    assert dataset.spec.load_options["subdirs"] == ("zh-CN",)


@pytest.mark.parametrize("language", ["", " en", ".", "..", "nested/en", "nested\\en"])
def test_common_voice_rejects_invalid_language_path(language: str) -> None:
    with pytest.raises(ValueError, match="language"):
        CommonVoice(language=language)


def test_dataset_root_uses_static_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATIC_HOME", "/data/static")

    assert dataset_root() == Path("/data/static/datasets/common_voice")


def test_dataset_root_uses_fudan_location_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.delenv("STATIC_HOME", raising=False)
    monkeypatch.setattr(Path, "exists", lambda _path: False)

    with pytest.warns(RuntimeWarning, match="STATIC_HOME"):
        assert dataset_root() == _locations.profile("fudan")["static_home"] / (
            "datasets/common_voice"
        )

    assert "STATIC_HOME" not in os.environ


def test_common_voice_sample_contains_speaker_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tmp_path / "cv-corpus-24.0-2025-12-05" / "en"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "clips" / "sample.mp3").write_bytes(b"")
    (corpus / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n"
        "speaker-1\tsample.mp3\tsentence-1\tHello.\tgeneral\t"
        "2\t0\tthirties\tfemale\t\t\ten\t\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))

    with context(ANYDATASET_HOME=tmp_path / "anydataset"):
        sample = next(iter(CommonVoice(root=tmp_path).load()))

    assert "ANYDATASET_HOME" not in os.environ
    audio = sample[(Role.DEFAULT, Modality.AUDIO)]

    assert isinstance(audio, AudioItem)
    assert audio.meta[AudioMeta.SPEAKER_ID] == "speaker-1"
    assert "client_id" not in audio.meta[AudioMeta.LABELS]


def test_common_voice_does_not_configure_derived_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tmp_path / "cv-corpus-24.0-2025-12-05" / "en"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )
    static_home = tmp_path / "static"
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.delenv("ANYDATASET_HOME", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    CommonVoice(root=tmp_path).load()

    assert "ANYDATASET_HOME" not in os.environ
    assert "HF_HOME" not in os.environ


def test_common_voice_quality_reuses_unbounded_shared_speech_rule() -> None:
    source = CommonVoice().quality()

    assert len(source.filters.stages) == 1
    stage = source.filters.stages[0]
    assert stage.rule == speech_quality_rule()
    assert len(speech_quality_pipeline(SpeechQualityProfile.GENERATED).stages) == 2
    assert stage.labels == SPEECH_FILTER_LABELS
    assert stage.metrics is SPEECH_FILTER_METRICS
    assert profile_payload()["max_duration_seconds"] is None
    assert profile_payload()["max_seconds_per_text_unit"] is None
    generated = profile_payload(SpeechQualityProfile.GENERATED)
    assert generated["max_duration_seconds"] == 60.0
    assert generated["max_seconds_per_text_unit"] == 1.0
