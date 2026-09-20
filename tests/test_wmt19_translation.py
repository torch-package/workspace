from __future__ import annotations

import pickle
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from anydataset import AnyDataset, FilterRule, Lang, Preset
from anydataset.dataset import CostBatching, MapStyleABC, SampleIdentity
from anydataset.provider import TranslationProviderFactory
from anydataset.store import MaterializationStatus
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView
from anytrain.translation.qwen import QwenTranslationLoadOptions

from scripts.wmt19 import translation as translation_script
from scripts.wmt19.translation import (
    QwenDecodedTargetTokens,
    QwenPromptCost,
    _new_sample_limit,
    prompt_estimators,
)
from scripts.wmt19.translation import (
    parse_args as parse_translation_args,
)
from scripts.wmt19.translation_filter import parse_args as parse_filter_args
from zhuyin.datasets.wmt19 import translation as resource_module
from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation import Direction, direction_for_branch, qwen_spec
from zhuyin.models import QWEN_TRANSLATION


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


class _WMT19Rows:
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[str, dict[str, str]]:
        values = (
            {
                "zh": "\u4eba\u53e3\u8fbe\u52306.8\u4ebf\u3002",
                "en": "The population reached 680 million.",
            },
            {
                "zh": "\u4ef7\u503c1.5\u4ebf\u7f8e\u5143\u3002",
                "en": "It was worth $1.5 trillion.",
            },
        )
        return {"translation": values[index]}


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
            f"{target.value}:{text}" for text, target in zip(texts, target_languages, strict=True)
        )


class _Tokenizer:
    padding_side = "left"

    def apply_chat_template(self, messages, **_options):
        return "\n".join(message["content"] for message in messages)

    def __call__(self, prompt, *, add_special_tokens):
        assert add_special_tokens is True
        return {"input_ids": prompt.split()}


def _accept_all_factory():
    return lambda _sample: True


def test_translation_default_root_uses_shared_dataset_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))

    assert translations(split="train").output_dir == (
        tmp_path / "datasets/wmt19/machine_translation/qwen3-0.6b/train"
    )


def test_resource_reads_fixed_flat_and_direction_views(tmp_path, monkeypatch) -> None:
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
    assert source.branch("zh-en")._options().cost_batching == CostBatching()
    assert source.branch("zh-en")._options().shuffle is True
    assert source.branch("zh-en")._options().seed == 0
    source.branch("zh-en").produce(device="cpu", max_new_samples=2)
    source.branch("en-zh").produce(device="cpu", max_new_samples=2)
    source.seal()

    monkeypatch.setattr(
        translation_script,
        "resolve_devices",
        lambda *_args, **_kwargs: pytest.fail("loading published translations resolved devices"),
    )
    with monkeypatch.context() as context:
        context.setattr(
            "anydataset._translation.catalog.CatalogStore._lock",
            lambda _self: pytest.fail("translation reads must not acquire a catalog lock"),
        )
        zh_en = resource.direction(source=Lang.ZH, target=Lang.EN).load()
        try:
            assert len(zh_en) == 2
            assert _text(zh_en[0], Role.TARGET) == "en:zh-0"
        finally:
            _close(zh_en)
        both = resource.load()
        try:
            assert len(both) == 4
        finally:
            _close(both)


@pytest.mark.parametrize("view", ("collection", "direction"))
def test_missing_translation_load_does_not_create_catalog(
    tmp_path: Path,
    view: str,
) -> None:
    output = tmp_path / "missing"
    resource = translations(
        root=output,
        staging_dir=tmp_path / "staging",
        split="train[:2]",
        filter=None,
    )

    with pytest.raises(FileNotFoundError, match="translation source catalog does not exist"):
        if view == "collection":
            resource.load()
        else:
            resource.direction(source=Lang.ZH, target=Lang.EN).load()

    assert not output.exists()
    assert not (output / "sources.json").exists()
    assert not (output / ".sources.lock").exists()


def test_missing_translation_status_is_empty_without_creating_catalog(tmp_path: Path) -> None:
    output = tmp_path / "missing"
    resource = translations(
        root=output,
        staging_dir=tmp_path / "staging",
        split="train[:2]",
        filter=None,
    )

    statuses = resource.status()

    assert set(statuses) == {"zh-en", "en-zh"}
    assert all(status.expected_samples is None for status in statuses.values())
    assert all(status.completed_samples == 0 for status in statuses.values())
    assert all(not status.sealed for status in statuses.values())
    assert not output.exists()
    assert not (output / "sources.json").exists()
    assert not (output / ".sources.lock").exists()


def test_default_fixed_reads_project_committed_decisions_without_opening_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    split = "train[:2]"
    native = resource_module.wmt19.WMT19(split=split)

    def prepared_source() -> AnyDataset:
        dataset = AnyDataset.preset(
            Preset.WMT19,
            split=split,
            source_lang=Lang.ZH,
            target_lang=Lang.EN,
            revision=resource_module.wmt19.DEFAULT_DATASET_REVISION,
        )
        cast(Any, dataset)._dataset = _WMT19Rows()
        return dataset

    decisions = (
        resource_module.wmt19.policy(resource_module.wmt19.Filter.DEFAULT)
        .stages[0]
        .bind(
            dataset_factory=prepared_source,
            input_id=native.spec.id,
            max_new_samples=resource_module.wmt19.DEFAULT_DECISION_SAMPLES,
            allow_positional_sample_ids=True,
        )
    )
    decision_status = decisions.produce(
        device="cpu",
        num_workers=0,
        write_workers=0,
    )
    assert decision_status.completed_samples == decision_status.total_samples == 2

    monkeypatch.setattr(resource_module.wmt19, "raw", lambda **_options: prepared_source())
    resource = translations(
        root=tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split=split,
    )
    source = resource.bind(
        TranslationProviderFactory(_BackendFactory()),
        batch_size=2,
        fragment_samples=1,
    )
    source.branch("zh-en").produce(device="cpu", max_new_samples=2)
    source.branch("en-zh").produce(device="cpu", max_new_samples=2)
    source.seal()

    def fail_source(*_args: object, **_kwargs: object) -> None:
        pytest.fail("fixed translation read prepared or opened the WMT19 source")

    monkeypatch.setattr(resource_module.wmt19, "raw", fail_source)
    monkeypatch.setattr(resource_module.wmt19.WMT19, "load", fail_source)
    monkeypatch.setattr(AnyDataset, "prepare", fail_source)

    statuses = resource.status()
    assert statuses == resource.filter(None).status()
    assert statuses["zh-en"].completed_samples == 2
    assert statuses["en-zh"].completed_samples == 2

    selected = resource.direction(source=Lang.ZH, target=Lang.EN).load()
    complete = resource.filter(None).direction(source=Lang.ZH, target=Lang.EN).load()
    both = resource.load()
    try:
        assert len(selected) == 1
        assert isinstance(selected, SampleIdentity)
        assert selected.sample_id(0) == f"spec:{native.spec.id}:0"
        assert len(complete) == 2
        assert len(both) == 2
    finally:
        _close(both)
        _close(complete)
        _close(selected)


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
        "zh-en": resource.direction(source=Lang.ZH, target=Lang.EN),
        "en-zh": resource.direction(source=Lang.EN, target=Lang.ZH),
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
            dataset_factory=direction.open_live,
            labels=True,
            max_new_samples=1,
        )
        for branch, direction in directions.items()
    }
    readers = {
        branch: decision.open_live(poll_interval=0.01) for branch, decision in decisions.items()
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
        assert all(isinstance(reader, SampleIdentity) for reader in readers.values())
        assert {
            branch: reader.sample_id(0)
            for branch, reader in readers.items()
            if isinstance(reader, SampleIdentity)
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
            assert status.completed_samples == status.total_samples

        assert {branch: len(reader) for branch, reader in readers.items()} == {
            "zh-en": 2,
            "en-zh": 2,
        }
        assert all(reader.sealed for reader in readers.values())
    finally:
        for reader in readers.values():
            _close(reader)


def test_prompt_cost_reads_lightweight_wmt19_row() -> None:
    estimator = qwen_spec().token_estimator()
    estimator._tokenizer = _Tokenizer()
    cost = QwenPromptCost(direction_for_branch("en-zh"), estimator)

    value = cost({"translation": {"zh": "unused", "en": "source sentence"}})

    assert value > 256


def test_output_metric_counts_decoded_target_token_proxy() -> None:
    estimator = qwen_spec().token_estimator()
    estimator._tokenizer = _Tokenizer()
    metric = QwenDecodedTargetTokens(direction_for_branch("zh-en"), estimator)

    value = metric({(Role.TARGET, Modality.TEXT): _item("translated text", Lang.EN)})

    assert value == 2


def test_translation_cost_estimator_uses_workspace_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def ensure(_self: object, **kwargs: object) -> Path:
        calls.append(kwargs)
        return tmp_path / "snapshot"

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(source: str, **kwargs: object) -> _Tokenizer:
            assert source == str(tmp_path / "snapshot")
            assert kwargs == {"local_files_only": True}
            tokenizer = _Tokenizer()
            tokenizer.padding_side = "right"
            return tokenizer

    monkeypatch.setattr(type(QWEN_TRANSLATION), "ensure", ensure)
    load_options = QwenTranslationLoadOptions(
        cache_dir=tmp_path / "cache",
        local_files_only=True,
    )
    cost = prompt_estimators(load_options)["zh-en"]
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    value = cost({"translation": {"zh": "source sentence", "en": "unused"}})

    assert value > 256
    assert calls == [
        {"cache_dir": tmp_path / "cache", "local_files_only": True}
    ]
    assert cast(Any, cost.estimator).tokenizer_loaded


def test_translation_artifact_estimator_matches_anytrain_validation() -> None:
    workspace = translation_script.qwen_translation_estimator(
        QwenTranslationLoadOptions(local_files_only=True)
    )
    upstream = qwen_spec().token_estimator(
        QwenTranslationLoadOptions(local_files_only=True)
    )
    workspace._tokenizer = _Tokenizer()
    upstream._tokenizer = _Tokenizer()

    assert workspace.decoded_target_tokens("translated text") == (
        upstream.decoded_target_tokens("translated text")
    )
    for value in (123, "  "):
        with pytest.raises((TypeError, ValueError)) as workspace_error:
            workspace.decoded_target_tokens(value)  # type: ignore[arg-type]
        with pytest.raises(type(workspace_error.value)) as upstream_error:
            upstream.decoded_target_tokens(value)  # type: ignore[arg-type]
        assert str(workspace_error.value) == str(upstream_error.value)


def test_default_production_limit_covers_all_remaining_samples() -> None:
    assert _new_sample_limit(expected=100, completed=12, requested=None) == 88
    assert _new_sample_limit(expected=100, completed=12, requested=10) == 10


def test_translation_factory_keeps_published_identity() -> None:
    spec = qwen_spec()
    builder = translation_script.qwen_translation_factory
    factory = builder(QwenTranslationLoadOptions())

    assert pickle.loads(pickle.dumps(builder)) is builder
    assert cast(Any, factory).spec == spec
    assert resource_module.DEFAULT_DATASET_ID == "wmt19-qwen-machine-translation-v1"
    assert resource_module.DEFAULT_PROVIDER_ID == (
        "qwen-translation-v1:Qwen/Qwen3-0.6B:"
        "c1899de289a04d12100db370d81485cdf75e47ca:max-new-tokens=256"
    )
    assert resource_module.RESOURCE_DIR.as_posix() == "wmt19/machine_translation/qwen3-0.6b"
    assert resource_module._source_id("train") == "wmt19-zh-en-train-c8a87a86736e"
    assert spec.model == "Qwen/Qwen3-0.6B"
    assert spec.revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    assert spec.dtype == "bfloat16"
    assert spec.max_new_tokens == 256


def test_translation_cli_leaves_physical_paths_to_resource_defaults() -> None:
    args = parse_translation_args(["produce", "--branch", "zh-en"])

    assert args.root is None
    assert args.staging_dir is None
    assert args.device == "auto"


def test_translation_status_has_no_production_arguments() -> None:
    args = parse_translation_args(["status"])

    assert args.command == "status"
    assert not hasattr(args, "branch")
    assert not hasattr(args, "device")
    assert not hasattr(args, "cache_dir")


def test_translation_status_does_not_resolve_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = MaterializationStatus(tmp_path, None, 0, False)
    resource = _ScriptResource(_ScriptSource(_ScriptBranch(status, status)))

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("translation status resolved devices")

    monkeypatch.setattr(translation_script, "translations", lambda **_options: resource)
    monkeypatch.setattr(translation_script, "resolve_devices", fail)

    translation_script.main(["status", "--root", str(tmp_path)])

    assert resource.bind_calls == []
    assert '"completed_samples": 0' in capsys.readouterr().out


def test_translation_produce_resolves_once_and_passes_frozen_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = MaterializationStatus(tmp_path, 2, 0, False)
    after = MaterializationStatus(tmp_path, 2, 1, False)
    branch = _ScriptBranch(before, after)
    source = _ScriptSource(branch)
    resource = _ScriptResource(source)
    selected = _BackendFactory()
    builder_calls: list[QwenTranslationLoadOptions] = []
    device_calls: list[object] = []

    def builder(load_options: QwenTranslationLoadOptions) -> _BackendFactory:
        builder_calls.append(load_options)
        return selected

    def resolve_devices(devices: object) -> tuple[str, ...]:
        device_calls.append(devices)
        return ("cuda:4", "cuda:5")

    monkeypatch.setattr(translation_script, "translations", lambda **_options: resource)
    monkeypatch.setattr(translation_script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(translation_script, "qwen_translation_factory", builder)
    monkeypatch.setattr(translation_script, "read_costs", lambda _path, **_kwargs: None)
    monkeypatch.setattr(_ScriptResource, "direction", lambda self, **kwargs: translations().direction(**kwargs), raising=False)

    translation_script.main(
        [
            "produce",
            "--branch",
            "zh-en",
            "--device",
            "cuda:7",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--max-new-samples",
            "1",
        ]
    )

    assert device_calls == ["cuda:7"]
    assert len(builder_calls) == 1
    load_options = builder_calls[0]
    assert load_options.cache_dir == tmp_path / "cache"
    assert load_options.local_files_only is True
    assert len(resource.bind_calls) == 1
    provider, _options = resource.bind_calls[0]
    assert provider.backend_factory is selected
    assert branch.production_status_calls == 1
    assert branch.produce_calls == [{"device": ("cuda:4", "cuda:5"), "max_new_samples": 1}]
    assert isinstance(branch.produce_calls[0]["device"], tuple)
    assert '"branch": "zh-en"' in capsys.readouterr().out


def test_translation_direction_exposes_pair_and_stable_branch_identity(tmp_path) -> None:
    direction = translations(
        root=tmp_path / "output",
        staging_dir=tmp_path / "staging",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)

    assert direction.source_language is Lang.ZH
    assert direction.target_language is Lang.EN
    assert direction.branch_id == "zh-en"
    assert direction.input_id == (
        "translation-request-v3:"
        f"{resource_module._source_id('train[:2]')}:source>target:en"
    )
    assert not (tmp_path / "output").exists()


def test_translation_direction_rejects_unsupported_pair(tmp_path) -> None:
    resource = translations(root=tmp_path / "output", filter=None)

    with pytest.raises(ValueError, match="must be zh->en or en->zh"):
        resource.direction(source=Lang.DE, target=Lang.EN)


def test_translation_direction_rejects_noncanonical_binding(tmp_path) -> None:
    resource = translations(root=tmp_path / "output", filter=None)

    with pytest.raises(ValueError, match="canonical WMT19 binding"):
        resource_module.WMT19TranslationDirection(
            resource,
            Direction("custom", Lang.ZH, Lang.EN, Role.SOURCE, Role.TARGET),
        )


def test_translation_direction_status_does_not_open_source(tmp_path, monkeypatch) -> None:
    def load_source(**_options: object) -> MapStyleABC:
        raise AssertionError("status must not open the WMT19 source")

    monkeypatch.setattr(resource_module.wmt19, "raw", load_source)
    status = (
        translations(
            root=tmp_path / "output",
            staging_dir=tmp_path / "staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .status()
    )

    assert status.expected_samples is None
    assert status.completed_samples == 0
    assert not status.sealed


def test_translation_filter_window_is_fixed_to_materialization_fragments() -> None:
    args = parse_filter_args(["produce", "--branch", "zh-en"])

    assert not hasattr(args, "decision_window")
    assert args.device == "auto"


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


class _ScriptBranch:
    def __init__(
        self,
        before: MaterializationStatus,
        after: MaterializationStatus,
    ) -> None:
        self.before = before
        self.after = after
        self.produce_calls: list[dict[str, object]] = []
        self.production_status_calls = 0

    def status(self) -> MaterializationStatus:
        return self.before

    def production_status(self) -> MaterializationStatus:
        self.production_status_calls += 1
        return self.before

    def produce(self, **kwargs: object) -> MaterializationStatus:
        self.produce_calls.append(dict(kwargs))
        return self.after


class _ScriptSource:
    def __init__(self, branch: _ScriptBranch) -> None:
        self._branch = branch
        self.sealed = False

    def branch(self, name: str) -> _ScriptBranch:
        assert name == "zh-en"
        return self._branch

    def status(self) -> dict[str, MaterializationStatus]:
        return {"zh-en": self._branch.after}

    def seal(self) -> None:
        self.sealed = True


class _ScriptResource:
    def __init__(self, source: _ScriptSource) -> None:
        self.source = source
        self.bind_calls: list[tuple[TranslationProviderFactory, dict[str, object]]] = []

    def status(self) -> dict[str, MaterializationStatus]:
        return self.source.status()

    def bind(
        self,
        provider: TranslationProviderFactory,
        **kwargs: object,
    ) -> _ScriptSource:
        self.bind_calls.append((provider, dict(kwargs)))
        return self.source
