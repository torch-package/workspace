"""Centralized ASR keeps its parameter contract while the corpora are unavailable."""

from __future__ import annotations

import pytest

from zhuyin.datasets.centralized_asr import DEFAULT_STYLE, STYLES, CentralizedASR


def test_resource_validates_dataset_root_and_style() -> None:
    resource = CentralizedASR(dataset="en_ted")

    assert (resource.style, resource.root) == (DEFAULT_STYLE, None)
    assert set(STYLES) == {"map"}
    with pytest.raises(ValueError, match="CentralizedASR dataset"):
        CentralizedASR(dataset="   ")
    with pytest.raises(ValueError, match="CentralizedASR style"):
        CentralizedASR(dataset="en_ted", style="iterable")
    with pytest.raises(TypeError, match="CentralizedASR root"):
        CentralizedASR(dataset="en_ted", root=3)  # type: ignore[arg-type]


def test_opening_a_corpus_fails_explicitly_while_sources_are_unavailable() -> None:
    resource = CentralizedASR(dataset="en_ted", style="map")

    with pytest.raises(RuntimeError, match="not available in this workspace checkout"):
        resource.load()
    with pytest.raises(RuntimeError, match="not available in this workspace checkout"):
        resource.tokenize("longcat")
