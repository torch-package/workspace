from __future__ import annotations

from pathlib import Path

import pytest

from zhuyin.datasets._qwen_tts_grid import (
    SPEAKER_GRID_DATASETS_HOME_ENV,
    SPEAKER_GRID_DEFAULT_VARIANT,
    SPEAKER_GRID_ROOT_ENV,
    speaker_grid_resource,
    speaker_grid_root,
    speaker_grid_variant,
)
from zhuyin.datasets.wmt19 import qwen_tts


def test_speaker_grid_root_uses_shared_dataset_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SPEAKER_GRID_DATASETS_HOME_ENV, str(tmp_path / "datasets"))

    assert speaker_grid_root() == (
        tmp_path
        / "datasets"
        / "wmt19_qwen_tts_speaker_grid"
        / SPEAKER_GRID_DEFAULT_VARIANT
    )
    assert speaker_grid_root(codec="bicodec", variant="train_2_3") == (
        tmp_path
        / "datasets"
        / "wmt19_qwen_tts_speaker_grid_bicodec"
        / "train_2_3"
    )
    assert speaker_grid_variant(offset=2, limit=3) == "train_2_3"


def test_speaker_grid_root_env_overrides_dataset_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SPEAKER_GRID_DATASETS_HOME_ENV, str(tmp_path / "datasets"))
    monkeypatch.setenv(SPEAKER_GRID_ROOT_ENV, str(tmp_path / "waveform"))
    monkeypatch.setenv(
        speaker_grid_resource("longcat").root_env,
        str(tmp_path / "longcat"),
    )

    assert speaker_grid_root() == tmp_path / "waveform"
    assert speaker_grid_root(codec="longcat") == tmp_path / "longcat"
    assert qwen_tts.SPEAKER_GRID_ROOT_ENV == SPEAKER_GRID_ROOT_ENV
    assert qwen_tts.DEFAULT_VARIANT == SPEAKER_GRID_DEFAULT_VARIANT


def test_speaker_grid_root_rejects_empty_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SPEAKER_GRID_ROOT_ENV, "")

    with pytest.raises(ValueError, match=SPEAKER_GRID_ROOT_ENV):
        speaker_grid_root()
