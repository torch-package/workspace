from __future__ import annotations

import json
from pathlib import Path

import pytest
from anydataset.types import AudioView, Role

from zhuyin.datasets.wmt19 import _qwen_tts_resource as resource
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    DEFAULT_QWEN_TRANSLATION_SPEECH_LINEAGE,
    SPEAKER_GRID_DEFAULT_VARIANT,
    published_speaker_grid_variant,
    speaker_grid_resource,
    speaker_grid_root,
    speaker_grid_variant,
    translation_speech_resource,
)


def test_speaker_grid_root_uses_shared_dataset_home(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(resource, "datasets_home", lambda: tmp_path / "datasets")

    assert speaker_grid_root() == (
        tmp_path
        / "datasets"
        / "wmt19/qwen_tts/speaker_grid/waveform"
        / SPEAKER_GRID_DEFAULT_VARIANT
    )
    assert speaker_grid_root(tokenizer="bicodec", variant="train_2_3") == (
        tmp_path / "datasets" / "wmt19/qwen_tts/speaker_grid/tokenizer/bicodec" / "train_2_3"
    )
    assert speaker_grid_root(tokenizer="dac", variant="train_2_3") == (
        tmp_path / "datasets" / "wmt19/qwen_tts/speaker_grid/tokenizer/dac" / "train_2_3"
    )
    assert speaker_grid_variant(offset=2, limit=3) == "train_2_3"
    assert published_speaker_grid_variant().startswith("train_0_10000_v2_")


def test_speaker_grid_root_accepts_explicit_standard_store(tmp_path: Path) -> None:
    assert speaker_grid_root(tmp_path / "waveform") == tmp_path / "waveform"
    assert speaker_grid_root(tmp_path / "longcat", tokenizer="longcat") == (tmp_path / "longcat")
    assert speaker_grid_resource().relative_dir == Path("speaker_grid") / "waveform"
    assert speaker_grid_resource("longcat").relative_dir == (
        Path("speaker_grid") / "tokenizer" / "longcat"
    )


def test_speaker_grid_resources_bind_each_physical_audio_view() -> None:
    assert {
        name: speaker_grid_resource(name).audio_view
        for name in (None, "bicodec", "dac", "glm4", "longcat")
    } == {
        None: AudioView.WAVEFORM,
        "bicodec": AudioView.BICODEC,
        "dac": AudioView.DAC,
        "glm4": AudioView.GLM4,
        "longcat": AudioView.LONGCAT,
    }


def test_translation_speech_publishes_selected_default_without_remapping_legacy() -> None:
    cycle_v1 = translation_speech_resource("cycle_v1")
    random_v2 = translation_speech_resource("random_v2")
    cycle_v2 = translation_speech_resource("cycle_v2")
    cycle_v3 = translation_speech_resource("cycle_v3")

    assert DEFAULT_QWEN_TRANSLATION_SPEECH_LINEAGE == "cycle_v3"
    assert translation_speech_resource() == cycle_v3
    assert cycle_v2.selected_input is True
    assert cycle_v2.dataset_id == "wmt19-qwen-translation-speech-v3"
    assert cycle_v2.engine == "torch"
    assert cycle_v2.batch_size == 32
    assert cycle_v3.selected_input is True
    assert cycle_v3.dataset_id == "wmt19-qwen-translation-speech-v4"
    assert cycle_v3.engine == "vllm_omni"
    assert cycle_v3.batch_size == 4
    assert cycle_v3.translation_dir == (
        Path("wmt19/machine_translation/qwen3-0.6b/model-v2-selection-v1")
    )
    assert cycle_v3.speech_dir == Path("text_to_speech/qwen/cycle-v3")
    assert cycle_v1.selected_input is False
    assert cycle_v1.dataset_id == "wmt19-qwen-translation-speech-v1"
    assert cycle_v1.translation_dir == Path("wmt19/machine_translation/qwen3-0.6b")
    assert cycle_v1.speech_dir == Path("text_to_speech/qwen/cycle-v1")
    assert random_v2.selected_input is False
    assert random_v2.dataset_id == "wmt19-qwen-translation-speech-v2"
    assert random_v2.translation_dir == cycle_v1.translation_dir
    assert random_v2.speech_dir == Path("text_to_speech/qwen/random-v2")


def test_manifest_parser_accepts_legacy_and_source_sample_ids(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy"
    current = tmp_path / "current"
    _write_manifest(legacy, sample_id=None)
    _write_manifest(current, sample_id="wmt19-source-7")

    legacy_speakers, legacy_rows = resource.load_speaker_grid_manifest(legacy)
    current_speakers, current_rows = resource.load_speaker_grid_manifest(current)

    assert legacy_speakers == current_speakers == ("Vivian", "Ryan")
    assert legacy_rows == (resource.SpeakerGridRow(7, Role.SOURCE, None),)
    assert current_rows == (resource.SpeakerGridRow(7, Role.SOURCE, "wmt19-source-7"),)


def test_v2_summary_rejects_jsonl_digest_drift(tmp_path: Path) -> None:
    _write_manifest(tmp_path, sample_id="wmt19-source-7")
    resource.speaker_grid_summary_manifest_path(tmp_path).write_text(
        json.dumps(
            {
                "schema": "workspace-wmt19-qwen-speaker-grid-manifest-v2",
                "manifest_sha256": "0" * 64,
                "flat_sample_count": 2,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="publication is incomplete"):
        resource.load_speaker_grid_manifest(tmp_path)


def _write_manifest(root: Path, *, sample_id: str | None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = resource.speaker_grid_manifest_path(root)
    lines = []
    for flat_index, speaker_id in enumerate(("Vivian", "Ryan")):
        entry = {
            "flat_index": flat_index,
            "source_index": 7,
            "role": Role.SOURCE.value,
            "speaker_id": speaker_id,
        }
        if sample_id is not None:
            entry["sample_id"] = sample_id
        lines.append(json.dumps(entry, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
