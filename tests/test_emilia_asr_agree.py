from __future__ import annotations

import pytest
from anydataset import Lang
from anydataset.filter import FilterPipeline

from zhuyin.datasets import emilia
from zhuyin.datasets.emilia_asr_agree import (
    asr_agree_rule,
    normalize_en,
    rule_payload,
)


def test_normalize_en_matches_seed_tts_eval() -> None:
    # ``zhon`` ships with the runtimes that evaluate the agreement filter, not
    # with the local py312 development environment.
    pytest.importorskip("zhon")

    # Punctuation is deleted (not replaced by spaces); apostrophe is kept.
    assert normalize_en("Hello, World!") == "hello world"
    assert normalize_en("It's fine.") == "it's fine"
    assert normalize_en("  A  B  ") == "a b"
    assert normalize_en("Hello,World!") == "helloworld"


def test_asr_agree_rule_identity_is_pinned() -> None:
    rule = asr_agree_rule()
    payload = rule_payload()
    assert rule.name == "emilia_asr_agree_qwen3_0p6b_en_v2"
    assert rule.rule_id == "emilia_asr_agree"
    assert rule.version == "2"
    assert rule.content_id == payload["content_id"]
    assert payload["model_id"] == "Qwen/Qwen3-ASR-0.6B"
    assert payload["norm_protocol"] == "emilia-asr-agree-en-seed-tts-eval-v1"
    assert payload["vote"] == "exact-after-norm"


def test_asr_agree_appends_stable_filter_stage() -> None:
    resource = emilia.Emilia(language=Lang.EN, subset="emilia").asr_agree()
    assert isinstance(resource.filters, FilterPipeline)
    assert len(resource.filters.stages) == 1
    stage = resource.filters.stages[0]
    assert stage.rule.version == "2"
    assert stage.rule.content_id is not None
    binding = resource._tokenization_binding("longcat")
    assert binding.selection_factory is not None
    # git/future MaterializedViewBinding has no decision_source kwarg; identity is
    # passed into selection_factory via source= at bind time instead.
    assert getattr(binding, "decision_source", None) is None


def test_asr_agree_rejects_unsupported_language() -> None:
    with pytest.raises(ValueError, match="supports languages en"):
        emilia.Emilia(language=Lang.ZH, subset="emilia").asr_agree()
