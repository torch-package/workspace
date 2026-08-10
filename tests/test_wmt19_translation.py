from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from anydataset import FilterRule, Lang
from anydataset.dataset import MapStyleABC
from anydataset.provider import TranslationProviderFactory
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView

from scripts.wmt19.translation import (
    QwenOutputTokens,
    QwenPromptCost,
    _new_sample_limit,
)
from scripts.wmt19.translation import (
    parse_args as parse_translation_args,
)
from scripts.wmt19.translation_filter import parse_args as parse_filter_args
from zhuyin.datasets.wmt19 import translation as resource_module
from zhuyin.datasets.wmt19 import translations


class _Pairs(MapStyleABC):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.TEXT): _item(f"zh-{index}", Lang.ZH),
            (Role.TARGET, Modality.TEXT): _item(f"en-{index}", Lang.EN),
        }

    def sample_id(self, index: int) -> str:
        return f"pair-{index}"


@dataclass(frozen=True)
class _BackendFactory:
    def __call__(self, _device: str) -> _Backend:
        return _Backend()


@dataclass(frozen=True)
class _Backend:
    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        assert len(source_languages) == len(texts)
        return tuple(
            f"{target.value}:{text}"
            for text, target in zip(texts, target_languages, strict=True)
        )


class _Tokenizer:
    def apply_chat_template(self, messages, **_options):
        return "\n".join(message["content"] for message in messages)

    def __call__(self, prompt, *, add_special_tokens):
        assert add_special_tokens is True
        return {"input_ids": prompt.split()}


def _accept_all_factory():
    return lambda _sample: True


def test_resource_reads_fixed_flat_and_language_views(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(resource_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train[:2]",
        filter=None,
    )
    source = resource.bind(
        TranslationProviderFactory(_BackendFactory()),
        batch_size=2,
        fragment_samples=1,
    )
    assert (
        source.branch("zh-en").materializer().cost_batching.oldest_pending_policy
        == "include"
    )
    source.branch("zh-en").produce(device="cpu", max_new_samples=2)
    source.branch("en-zh").produce(device="cpu", max_new_samples=2)
    source.seal()

    english = resource.language(Lang.EN).load()
    try:
        assert len(english) == 2
        assert _text(english[0], Role.TARGET) == "en:zh-0"
    finally:
        _close(english)
    both = resource.load()
    try:
        assert len(both) == 4
    finally:
        _close(both)


def test_direction_decisions_follow_committed_translation_fragments(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(resource_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train[:2]",
        filter=None,
    )
    source = resource.bind(
        TranslationProviderFactory(_BackendFactory()),
        batch_size=1,
        fragment_samples=1,
    )
    directions = {
        "zh-en": resource.language(Lang.EN),
        "en-zh": resource.language(Lang.ZH),
    }
    rule = FilterRule(
        "wmt19-generated-translation-test",
        _accept_all_factory,
        content_id="wmt19-generated-translation-test-v1",
    )

    for branch in directions:
        source.branch(branch).produce(device="cpu", max_new_samples=1)
    decisions = {
        branch: rule.bind(
            dataset_factory=language.open_live,
            labels=True,
            max_new_samples=1,
        )
        for branch, language in directions.items()
    }
    readers = {
        branch: decision.open_live(poll_interval=0.01)
        for branch, decision in decisions.items()
    }
    try:
        assert {branch: len(reader) for branch, reader in readers.items()} == {
            "zh-en": 0,
            "en-zh": 0,
        }

        for decision in decisions.values():
            status = decision.produce(
                device="cpu",
                batch_size=1,
                commit_samples=1,
                max_shard_samples=1,
                write_workers=0,
            )
            assert status.completed_samples == 1
        assert {
            branch: reader.sample_id(0) for branch, reader in readers.items()
        } == {
            "zh-en": "pair-0",
            "en-zh": "pair-0",
        }

        for branch in directions:
            source.branch(branch).produce(device="cpu", max_new_samples=1)
        for decision in decisions.values():
            status = decision.produce(
                device="cpu",
                batch_size=1,
                commit_samples=1,
                max_shard_samples=1,
                write_workers=0,
            )
            assert status.complete

        assert {branch: len(reader) for branch, reader in readers.items()} == {
            "zh-en": 2,
            "en-zh": 2,
        }
        assert all(reader.sealed for reader in readers.values())
    finally:
        for reader in readers.values():
            _close(reader)


def test_prompt_cost_reads_lightweight_wmt19_row() -> None:
    cost = QwenPromptCost(Role.TARGET, Lang.EN, Lang.ZH, None, True)
    cost._tokenizer = _Tokenizer()

    value = cost({"translation": {"zh": "unused", "en": "source sentence"}})

    assert value > 256


def test_output_metric_counts_actual_target_tokens() -> None:
    metric = QwenOutputTokens(Role.TARGET, Lang.EN, None, True)
    metric._tokenizer = _Tokenizer()

    value = metric(
        {(Role.TARGET, Modality.TEXT): _item("translated text", Lang.EN)}
    )

    assert value == 2


def test_default_production_limit_covers_all_remaining_samples() -> None:
    assert _new_sample_limit(expected=100, completed=12, requested=None) == 88
    assert _new_sample_limit(expected=100, completed=12, requested=10) == 10


def test_translation_cli_leaves_physical_paths_to_resource_defaults() -> None:
    args = parse_translation_args(["--branch", "zh-en"])

    assert args.root is None
    assert args.staging_dir is None


def test_translation_filter_window_matches_materialization_fragments() -> None:
    args = parse_filter_args(["produce", "--branch", "zh-en"])

    assert args.decision_window == resource_module.DEFAULT_FRAGMENT_SAMPLES


def _item(text: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: language},
    )


def _text(sample: Sample, role: Role) -> str:
    item = sample[role, Modality.TEXT]
    assert isinstance(item, TextItem)
    value = item.views[TextView.TEXT]
    assert isinstance(value, str)
    return value


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()
