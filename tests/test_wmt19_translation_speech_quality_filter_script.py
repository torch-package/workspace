from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts.wmt19 import translation_speech_quality_filter as script


class _Decisions:
    def status(self) -> DecisionStatus:
        return DecisionStatus(1, 1, {"accept": 1})


class _Speech:
    def __init__(self) -> None:
        self.profiles: list[str] = []

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(Path("/tmp/speech"), 1, 1, sealed=True)

    def quality_decisions(self, profile: str) -> _Decisions:
        self.profiles.append(profile)
        return _Decisions()


def test_status_uses_the_generated_speech_quality_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech = _Speech()
    translation = SimpleNamespace(
        status=lambda: MaterializationStatus(Path("/tmp/translation"), 1, 1, sealed=True)
    )
    resource = SimpleNamespace(resources=lambda: (translation, speech))
    monkeypatch.setattr(script, "_resource", lambda _args: resource)

    result = script.status(Namespace(branch="zh-en"))

    assert result["quality"] == {
        "total_samples": 1,
        "completed_samples": 1,
        "counts": {"accept": 1},
    }
    assert speech.profiles == [script.DEFAULT_QUALITY_PROFILE]
