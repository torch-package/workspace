"""RealSI keeps its direction contract while the evaluation set is unavailable."""

from __future__ import annotations

import pytest
from anydataset.types import Lang

from zhuyin.datasets.realsi import DEFAULT_SPLIT, DIRECTIONS, RealSI


def test_resource_validates_direction_and_exposes_languages() -> None:
    forward = RealSI(direction="en2zh")
    backward = RealSI(direction="zh2en")

    assert (forward.source_lang, forward.target_lang) == (Lang.EN, Lang.ZH)
    assert (backward.source_lang, backward.target_lang) == (Lang.ZH, Lang.EN)
    assert forward.split == DEFAULT_SPLIT == "test"
    assert set(DIRECTIONS) == {"en2zh", "zh2en"}


@pytest.mark.parametrize("direction", ["zh2fr", "", "EN2ZH", 3])
def test_resource_rejects_unknown_direction(direction: object) -> None:
    with pytest.raises(ValueError, match="RealSI direction"):
        RealSI(direction=direction)  # type: ignore[arg-type]


def test_tokenize_fails_explicitly_while_the_source_is_unavailable() -> None:
    with pytest.raises(RuntimeError, match="not available in this workspace checkout"):
        RealSI(direction="en2zh").tokenize("longcat")
