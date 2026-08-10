from __future__ import annotations

from pathlib import Path

from zhuyin.datasets.wmt19 import _qwen_tts_resource as resource
from zhuyin.datasets.wmt19 import qwen_tts
from zhuyin.datasets.wmt19.qwen_tts import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    speaker_grid_resource,
    speaker_grid_root,
    speaker_grid_variant,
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
        tmp_path
        / "datasets"
        / "wmt19/qwen_tts/speaker_grid/tokenizer/bicodec"
        / "train_2_3"
    )
    assert speaker_grid_variant(offset=2, limit=3) == "train_2_3"


def test_speaker_grid_root_accepts_explicit_standard_store(tmp_path: Path) -> None:
    assert speaker_grid_root(tmp_path / "waveform") == tmp_path / "waveform"
    assert speaker_grid_root(tmp_path / "longcat", tokenizer="longcat") == (
        tmp_path / "longcat"
    )
    assert qwen_tts.DEFAULT_VARIANT == SPEAKER_GRID_DEFAULT_VARIANT
    assert speaker_grid_resource().relative_dir == Path("speaker_grid") / "waveform"
    assert speaker_grid_resource("longcat").relative_dir == (
        Path("speaker_grid") / "tokenizer" / "longcat"
    )
