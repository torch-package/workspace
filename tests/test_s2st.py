from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.synthesis.s2st import (
    ReferenceAudio,
    S2STLayout,
    S2STStage,
    SpeakerList,
)
from anydataset.types import AudioItem, AudioMeta, Modality, Role, Sample

from zhuyin.datasets import s2st


class _Rows(MapStyleABC):
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        return {}


@dataclass(frozen=True)
class _DecisionPrefix:
    dataset: MapStyleABC

    def load(self) -> MapStyleABC:
        return self.dataset


def test_default_source_uses_wmt19_only_as_two_monolingual_slots(
    tmp_path: Path,
) -> None:
    resource = s2st.source(root=tmp_path)

    assert tuple(item.language for item in resource.config.languages) == (
        Lang.ZH,
        Lang.EN,
    )
    assert resource.config.languages[0].sources[0].text == (
        Role.SOURCE,
        Modality.TEXT,
    )
    assert resource.config.languages[1].sources[0].text == (
        Role.TARGET,
        Modality.TEXT,
    )
    assert all(slot.audio is None for slot in resource.config.slots)
    assert isinstance(resource.config.voice, SpeakerList)
    assert s2st.DEFAULT_SPEAKERS == ("vivian", "ryan")
    assert resource.config.voice.speakers == s2st.DEFAULT_SPEAKERS


def test_default_wmt19_source_reads_committed_decision_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def decisions(**kwargs: object) -> _DecisionPrefix:
        calls.append(dict(kwargs))
        return _DecisionPrefix(_Rows(3))

    def unexpected_load(**_kwargs: object) -> object:
        raise AssertionError("S2ST WMT19 source must not call blocking wmt19.load().")

    monkeypatch.setattr(s2st.wmt19, "decisions", decisions)
    monkeypatch.setattr(s2st.wmt19, "load", unexpected_load)
    resource = s2st.source(root=tmp_path)

    dataset = resource.config.languages[0].sources[0].dataset()

    assert len(dataset) == 3
    assert calls == [
        {
            "split": s2st.wmt19.DEFAULT_SPLIT,
            "filter": s2st.wmt19.Filter.DEFAULT.value,
            "max_new_samples": s2st.wmt19.DEFAULT_DECISION_SAMPLES,
            "revision": s2st.wmt19.DEFAULT_DATASET_REVISION,
        }
    ]


def test_same_physical_source_can_be_declared_as_multiple_slots(tmp_path: Path) -> None:
    resource = s2st.source(
        root=tmp_path,
        languages={
            "zh": [
                {"name": "zh-primary", "dataset": "wmt19.zh"},
                {"name": "zh-repeat", "dataset": "wmt19.zh"},
            ],
            "en": [{"name": "en-primary", "dataset": "wmt19.en"}],
        },
    )

    assert tuple(slot.name for slot in resource.config.slots) == (
        "zh-primary",
        "zh-repeat",
        "en-primary",
    )
    assert (
        resource.config.languages[0].sources[0].dataset_id
        == resource.config.languages[0].sources[1].dataset_id
    )


def test_reference_tts_requires_audio_sources_and_covost2_provides_them(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="reference voice requires"):
        s2st.source(root=tmp_path, tts="moss-tts-v1.5")

    resource = s2st.source(
        root=tmp_path,
        tts="moss-tts-v1.5",
        languages={
            "zh": [
                {
                    "name": "covost-zh",
                    "dataset": "covost2",
                    "options": {"source_lang": "zh", "target_lang": "en"},
                }
            ],
            "en": [
                {
                    "name": "covost-en",
                    "dataset": "covost2",
                    "options": {"source_lang": "en", "target_lang": "zh"},
                }
            ],
        },
    )

    assert isinstance(resource.config.voice, ReferenceAudio)
    assert all(slot.audio == (Role.SOURCE, Modality.AUDIO) for slot in resource.config.slots)


def test_missing_status_and_load_are_read_only(
    tmp_path: Path,
) -> None:
    resource = s2st.source(root=tmp_path)
    status = resource.status()

    assert status.missing
    assert status.expected_samples == 0
    assert status.published_samples == 0
    assert status.pending_samples == 0
    assert status.sealed is False
    with resource.load() as dataset:
        assert len(dataset) == 0


def test_stage_load_and_status_select_independent_catalogs(tmp_path: Path) -> None:
    resource = s2st.source(root=tmp_path)

    assert resource.status().stage is S2STStage.TTS
    assert resource.status(stage="source").stage is S2STStage.SOURCE
    for stage in S2STStage:
        assert resource.status(stage=stage).stage is stage
        with resource.load(stage=stage) as dataset:
            assert len(dataset) == 0


def test_corrupt_catalog_fails_instead_of_falling_back_to_toy(
    tmp_path: Path,
) -> None:
    (tmp_path / "catalog.json").write_text("not json", encoding="utf-8")

    resource = s2st.source(root=tmp_path)

    with pytest.raises(ValueError):
        resource.status()
    with pytest.raises(ValueError):
        resource.load()


def test_generate_exposes_only_decision_translation_and_tts_factories(tmp_path: Path) -> None:
    resource = s2st.source(root=tmp_path)

    generation = resource.generate()

    assert generation.lineage_id == resource.lineage_id
    assert tuple(generation.factories) == ("decisions", "translation", "tts")
    for name, factory in generation.factories.items():
        assert factory.command[-1] == name
        assert factory.environment["S2ST_FACTORY"] == name
        assert factory.environment["S2ST_ROOT"] == str(tmp_path.resolve())
        payload = json.loads(factory.environment["S2ST_CONFIG_JSON"])
        assert payload["lineage_id"] == resource.lineage_id
        assert payload["growth"] == {
            "initial_sources": 8,
            "interval_sources": 256,
        }
    assert "training" not in generation.factories
    assert "codec" not in generation.factories


def test_generate_keeps_factory_placement_options_and_profiles_independent(
    tmp_path: Path,
) -> None:
    resource = s2st.source(root=tmp_path)

    generation = resource.generate(
        decisions=s2st.FactorySpec(
            options={"batch_size": 4096, "device": "cpu"},
            num_workers=3,
        ),
        translation=s2st.FactorySpec(
            devices=("0", "1"),
            options={"batch_size": 16},
            num_workers=2,
        ),
        tts=s2st.FactorySpec(
            devices=("2", "3"),
            options={"max_new_tokens": 96, "temperature": 0.7},
            num_workers=4,
        ),
    )

    decisions = generation.factories["decisions"]
    translation = generation.factories["translation"]
    tts = generation.factories["tts"]
    assert decisions.spec.devices == ()
    assert translation.spec.devices == ("0", "1")
    assert tts.spec.devices == ("2", "3")
    assert "CUDA_VISIBLE_DEVICES" not in decisions.environment
    assert translation.environment["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert tts.environment["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert decisions.environment["S2ST_NUM_WORKERS"] == "3"
    assert translation.environment["S2ST_NUM_WORKERS"] == "2"
    assert tts.environment["S2ST_NUM_WORKERS"] == "4"
    assert json.loads(decisions.environment["S2ST_FACTORY_OPTIONS_JSON"]) == {
        "batch_size": 4096,
        "device": "cpu",
    }
    assert json.loads(translation.environment["S2ST_FACTORY_OPTIONS_JSON"]) == {
        "batch_size": 16
    }
    assert json.loads(tts.environment["S2ST_FACTORY_OPTIONS_JSON"]) == {
        "max_new_tokens": 96,
        "temperature": 0.7,
    }
    assert decisions.environment["S2ST_PROFILE_PATH"] == str(
        tmp_path / "profiles" / "decisions.jsonl"
    )
    assert translation.environment["S2ST_PROFILE_PATH"] == str(
        tmp_path / "profiles" / "translation.jsonl"
    )
    assert tts.environment["S2ST_PROFILE_PATH"] == str(
        tmp_path / "profiles" / "tts.jsonl"
    )


def test_factory_spec_rejects_invalid_placement_or_options() -> None:
    with pytest.raises(ValueError, match="unique"):
        s2st.FactorySpec(devices=("0", "0"))
    with pytest.raises(ValueError, match="must not be empty"):
        s2st.FactorySpec(devices=("",))
    with pytest.raises(TypeError, match="JSON serializable"):
        s2st.FactorySpec(options={"bad": object()})
    with pytest.raises(ValueError, match="non-negative"):
        s2st.FactorySpec(num_workers=-1)


def test_toy_uses_all_slots_and_keeps_one_speaker_per_family(tmp_path: Path) -> None:
    resource = s2st.source(
        root=tmp_path,
        initial_sources=5,
        languages={
            "zh": [
                {"name": "zh-a", "dataset": "wmt19.zh"},
                {"name": "zh-b", "dataset": "wmt19.zh"},
            ],
            "en": [{"name": "en-a", "dataset": "wmt19.en"}],
        },
    )

    toy = resource.toy().load()

    assert len(toy) == 5
    for sample in toy:
        source_audio = sample[Role.SOURCE, Modality.AUDIO]
        target_audio = sample[Role.TARGET, Modality.AUDIO]
        assert isinstance(source_audio, AudioItem)
        assert isinstance(target_audio, AudioItem)
        assert source_audio.meta[AudioMeta.SPEAKER_ID] == target_audio.meta[
            AudioMeta.SPEAKER_ID
        ]


def test_sources_view_returns_one_row_per_family(tmp_path: Path) -> None:
    toy = s2st.source(
        root=tmp_path,
        initial_sources=4,
        layout=S2STLayout.SOURCES,
    ).toy().load()

    assert len(toy) == 4
    assert all((Role.TARGET, Modality.TEXT) not in sample for sample in toy)
