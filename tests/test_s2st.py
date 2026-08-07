from __future__ import annotations

import json
from pathlib import Path

import pytest
from anydataset import Lang
from anydataset.synthesis.s2st import ReferenceAudio, S2STLayout, SpeakerList
from anydataset.types import AudioItem, AudioMeta, Modality, Role

from zhuyin.datasets import s2st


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
    assert resource.config.voice.speakers == s2st.DEFAULT_SPEAKERS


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


def test_missing_access_returns_the_live_facade_needed_by_generation(
    tmp_path: Path,
) -> None:
    resource = s2st.source(root=tmp_path, poll_seconds=0.01, status_seconds=0.01)
    access = resource.access()

    assert access.state is s2st.AccessState.MISSING
    assert access.load() is access.dataset
    assert access.sealed is False
    with pytest.raises(s2st.MissingAccessError):
        access.require()
    access.load().close()


def test_corrupt_catalog_is_invalid_instead_of_falling_back_to_toy(
    tmp_path: Path,
) -> None:
    (tmp_path / "catalog.json").write_text("not json", encoding="utf-8")

    access = s2st.source(root=tmp_path).access()

    assert access.state is s2st.AccessState.INVALID
    with pytest.raises(s2st.InvalidAccessError):
        access.load()


def test_generate_exposes_only_translation_and_tts_factories(tmp_path: Path) -> None:
    resource = s2st.source(root=tmp_path)

    generation = resource.generate()

    assert generation.lineage_id == resource.lineage_id
    assert tuple(generation.factories) == ("translation", "tts")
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
