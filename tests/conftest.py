from __future__ import annotations

import pytest

_WORKSPACE_ENV_NAMES = (
    "LOCATION",
    "STATIC_HOME",
    "DYNAMIC_HOME",
    "ANYDATASET_HOME",
    "ANYTRAIN_HOME",
    "AUDIO_BPE_HOME",
    "BPE_CACHE_DIR",
    "MODELS_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TORCH_HOME",
    "ANYTRAIN_WHISPER_ROOT",
    "COSYVOICE_PROMPT_AUDIO",
)


@pytest.fixture(autouse=True)
def clean_workspace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _WORKSPACE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    # The suite asserts cluster-side default roots, so pin the location those
    # tests were written against. Tests that verify location resolution or the
    # local workstation default set or delete LOCATION themselves.
    monkeypatch.setenv("LOCATION", "fudan")


@pytest.fixture
def cost_source():
    """Small immutable already-produced cost reader for delegation tests."""
    from scripts.wmt19.costs import PromptCostPlan
    return lambda *values: PromptCostPlan("test-input", "test-estimator", tuple(values))
