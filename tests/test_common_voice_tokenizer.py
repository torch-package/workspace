from __future__ import annotations

from builtins import __import__ as builtins_import
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset import FilterRule
from anydataset.dataset import MapStyleABC, SampleIdentity
from anydataset.filter import BoundFilterPipeline, FilterDecision
from anydataset.provider import PinnedAudioTokenizerFactory
from anydataset.store import MaterializationStatus
from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    TextMeta,
    TextReq,
    TextView,
)

import zhuyin.datasets.common_voice as common_voice_module
from scripts.common_voice import tokenizer_view as workflow
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.common_voice import CommonVoice

LONGCAT = audio_tokenizer_binding("longcat")
DAC = audio_tokenizer_binding("dac")


class _FakeMaterializer:
    instances: list[_FakeMaterializer] = []

    def __init__(self, output_dir: str | Path, **kwargs: Any) -> None:
        self.output_dir = Path(output_dir)
        self.kwargs = kwargs
        self.open_kwargs: dict[str, Any] | None = None
        self.status_kwargs: dict[str, Any] | None = None
        self.produce_kwargs: dict[str, Any] | None = None

    def open(self, **kwargs: Any) -> object:
        self.instances.append(self)
        self.open_kwargs = kwargs
        return _OPENED

    def status(self, **kwargs: Any) -> MaterializationStatus:
        self.instances.append(self)
        self.status_kwargs = kwargs
        return MaterializationStatus(
            output_dir=self.output_dir,
            expected_samples=11,
            completed_samples=3,
            sealed=False,
        )

    def produce(self, **kwargs: Any) -> MaterializationStatus:
        self.instances.append(self)
        self.produce_kwargs = kwargs
        return MaterializationStatus(self.output_dir, 11, 11, True)


class _IdentitySource(MapStyleABC):
    def __init__(
        self,
        *,
        version: str = "24.0-2025-12-05",
        languages: tuple[str, ...] = ("en",),
    ) -> None:
        self.spec = SimpleNamespace(
            version=version,
            split="train",
            load_options={"subdirs": languages},
        )

    def __len__(self) -> int:
        return 1

    def __getitem__(self, _index: int) -> dict[Any, Any]:
        raise AssertionError("identity validation must not read source payloads")

    def sample_id(self, index: int) -> str:
        return f"identity-{index}"


class _FilterIdentitySource(_IdentitySource):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[Any, Any]:
        if index not in {0, 1}:
            raise IndexError(index)
        return {}


@dataclass(frozen=True)
class _AcceptFactory:
    def __call__(self) -> _Accept:
        return _Accept()


@dataclass(frozen=True)
class _Accept:
    def __call__(self, _sample: object) -> FilterDecision:
        return FilterDecision(label="accept", metrics={"accepted": True})


class _WorkflowView:
    def __init__(self, materialization: MaterializationStatus) -> None:
        self.materialization = materialization
        self.produce_kwargs: dict[str, Any] | None = None
        self.status_calls = 0

    def status(self) -> MaterializationStatus:
        self.status_calls += 1
        return self.materialization

    def produce(self, **kwargs: Any) -> MaterializationStatus:
        self.produce_kwargs = kwargs
        return self.materialization


_OPENED = object()


@pytest.fixture(autouse=True)
def _clear_materializers() -> None:
    _FakeMaterializer.instances.clear()


def test_tokenize_builds_native_materializer_contract_lazily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    dynamic_home = tmp_path / "dynamic"
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))
    monkeypatch.setattr("anydataset.store.binding.ViewMaterializer", _FakeMaterializer)
    monkeypatch.setattr(
        common_voice_module._CommonVoiceFactory,
        "__call__",
        lambda _self: pytest.fail("source factory must stay lazy"),
    )

    opened = CommonVoice(root=source_root).tokenize("longcat").load()

    assert opened is _OPENED
    materializer = _FakeMaterializer.instances[0]
    assert materializer.output_dir == (
        static_home / "datasets/common_voice_tokenized/longcat/en/train"
    )
    assert materializer.kwargs["staging_dir"] == (
        dynamic_home / "anydataset/materialize/common_voice_tokenized/longcat/en/train"
    )
    assert materializer.kwargs["split"] == "train"
    assert materializer.kwargs["dataset_id"] == "train"
    assert materializer.kwargs["provider_id"] == LONGCAT.provider_id
    assert "common_voice" not in LONGCAT.provider_id
    assert materializer.kwargs["output"] is AudioView.LONGCAT
    assert materializer.kwargs["input_id"] == common_voice_module._input_id(
        _IdentitySource()
    )
    assert materializer.kwargs["input_id_factory"] is None
    assert materializer.kwargs["keep_schema"] == {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
    }
    assert materializer.kwargs["schema"] == {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({AudioView.LONGCAT}),
            meta=frozenset(
                {
                    AudioMeta.DURATION,
                    AudioMeta.SPEAKER_ID,
                    AudioMeta.LABELS,
                }
            ),
        ),
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }
    assert materializer.open_kwargs is not None
    assert materializer.open_kwargs["selection_factory"] is None
    dataset_factory = materializer.open_kwargs["dataset_factory"]
    assert isinstance(dataset_factory, common_voice_module._CommonVoiceFactory)
    assert dataset_factory.root == (
        source_root / "cv-corpus-24.0-2025-12-05"
    )
    assert dataset_factory.language == "en"
    assert dataset_factory.sample_rate == LONGCAT.spec.sample_rate == 16_000


def test_dac_tokenize_uses_standard_store_and_frame_view_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    dynamic_home = tmp_path / "dynamic"
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))
    monkeypatch.setattr("anydataset.store.binding.ViewMaterializer", _FakeMaterializer)

    opened = CommonVoice(root=source_root).tokenize("dac").load()

    assert opened is _OPENED
    materializer = _FakeMaterializer.instances[0]
    assert materializer.output_dir == (
        static_home / "datasets/common_voice_tokenized/dac/en/train"
    )
    assert materializer.kwargs["staging_dir"] == (
        dynamic_home / "anydataset/materialize/common_voice_tokenized/dac/en/train"
    )
    assert materializer.kwargs["provider_id"] == DAC.provider_id
    assert materializer.kwargs["output"] is AudioView.DAC
    assert materializer.kwargs["schema"][(Role.DEFAULT, Modality.AUDIO)] == AudioReq(
        views=frozenset({AudioView.DAC}),
        meta=frozenset(
            {
                AudioMeta.DURATION,
                AudioMeta.SPEAKER_ID,
                AudioMeta.LABELS,
            }
        ),
    )
    assert materializer.open_kwargs is not None
    dataset_factory = materializer.open_kwargs["dataset_factory"]
    assert dataset_factory.sample_rate == DAC.spec.sample_rate == 44_100


def test_custom_tokenizer_roots_use_isolated_staging_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dynamic_home = tmp_path / "dynamic"
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))
    monkeypatch.setattr("anydataset.store.binding.ViewMaterializer", _FakeMaterializer)

    CommonVoice(root=source_root).tokenize(
        "longcat", root=tmp_path / "first"
    ).load()
    CommonVoice(root=source_root).tokenize(
        "longcat", root=tmp_path / "second"
    ).load()

    first, second = _FakeMaterializer.instances
    first_staging = first.kwargs["staging_dir"]
    second_staging = second.kwargs["staging_dir"]
    expected_parent = (
        dynamic_home / "anydataset/materialize/common_voice_tokenized/longcat/en/train"
    )
    assert first_staging.parent == expected_parent
    assert second_staging.parent == expected_parent
    assert first_staging != second_staging


def test_common_voice_input_identity_is_path_independent(tmp_path: Path) -> None:
    first = _corpus(tmp_path / "first", language="en", split="train")
    second = _corpus(tmp_path / "second", language="en", split="train")

    first_id = common_voice_module._input_id(CommonVoice(root=first).load())
    second_id = common_voice_module._input_id(CommonVoice(root=second).load())

    assert first_id == second_id
    assert first_id.startswith("common-voice-v1:")


def test_common_voice_input_identity_changes_with_snapshot() -> None:
    english = _IdentitySource(languages=("en",))
    chinese = _IdentitySource(languages=("zh-CN",))

    assert common_voice_module._input_id(english) != common_voice_module._input_id(chinese)


def test_common_voice_input_identity_rejects_multiple_languages() -> None:
    source = _IdentitySource(languages=("en", "zh-CN"))

    with pytest.raises(ValueError, match="exactly one language"):
        common_voice_module._input_id(source)


def test_filter_selections_share_physical_tokenization_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    rule = FilterRule(
        "first-quality",
        lambda: lambda _sample: True,
        version="v1",
        content_id="first-quality-v1",
    )
    other_rule = FilterRule(
        "second-quality",
        lambda: lambda _sample: False,
        version="v1",
        content_id="second-quality-v1",
    )
    raw = CommonVoice(root=source_root)
    first = raw.filter(rule, labels=True)
    second = raw.filter(other_rule, labels=True)

    raw_binding = raw._tokenization_binding("longcat")
    first_binding = first._tokenization_binding("longcat")
    second_binding = second._tokenization_binding("longcat")

    assert first_binding.output_dir == second_binding.output_dir == raw_binding.output_dir
    assert first_binding.staging_dir == second_binding.staging_dir == raw_binding.staging_dir
    assert first_binding.provider_id == second_binding.provider_id == raw_binding.provider_id
    assert (
        first_binding.dataset_id
        == second_binding.dataset_id
        == raw_binding.dataset_id
        == "train"
    )
    raw_input_id = raw_binding.input_id
    assert raw_input_id is not None
    assert raw_input_id == common_voice_module._input_id(_IdentitySource())
    assert first_binding.input_id == second_binding.input_id == raw_input_id
    assert raw_binding.input_id_factory is None
    assert first_binding.input_id_factory is None
    assert second_binding.input_id_factory is None
    assert first_binding.dataset_factory == second_binding.dataset_factory
    assert first_binding.dataset_factory == raw_binding.dataset_factory
    assert raw_binding.selection_factory is None
    assert isinstance(first_binding.selection_factory, BoundFilterPipeline)
    assert isinstance(second_binding.selection_factory, BoundFilterPipeline)
    assert first_binding.selection_factory.pipeline == first.filters
    assert second_binding.selection_factory.pipeline == second.filters
    assert first_binding.selection_factory != second_binding.selection_factory


def test_filter_appends_committed_stages_in_declaration_order() -> None:
    first = FilterRule(
        "first",
        lambda: lambda _sample: True,
        version="v1",
        content_id="first-v1",
    )
    second = FilterRule(
        "second",
        lambda: lambda _sample: True,
        version="v2",
        content_id="second-v2",
    )

    source = CommonVoice().filter(first, labels=True).filter(
        second,
        labels=("review", "accept"),
    )

    assert tuple(stage.rule for stage in source.filters.stages) == (first, second)
    assert tuple(stage.labels for stage in source.filters.stages) == (
        ("accept",),
        ("review", "accept"),
    )


def test_quality_decisions_bind_the_same_concrete_source_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    dataset = _IdentitySource()
    monkeypatch.setattr(
        common_voice_module._CommonVoiceFactory,
        "__call__",
        lambda _self: dataset,
    )

    decisions = CommonVoice(root=source_root).quality_decisions()

    assert decisions.input_id == common_voice_module._input_id(dataset)
    assert cast(Any, decisions.dataset_factory).root == (
        source_root / "cv-corpus-24.0-2025-12-05"
    )
    assert decisions.rule == CommonVoice().quality().filters.stages[0].rule
    assert decisions.labels == ("accept",)
    assert decisions.metrics is True
    assert decisions.max_new_samples == common_voice_module._DECISION_SAMPLES


def test_common_voice_freeze_keeps_source_identity_when_newer_corpus_appears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    source_root = tmp_path / "source"
    _corpus(source_root, language="en", split="train")
    source = CommonVoice(root=source_root)
    before = source.tokenize("longcat").input_id
    frozen = source.freeze()

    newer = source_root / "cv-corpus-25.0-2026-01-01" / "en"
    (newer / "clips").mkdir(parents=True)
    (newer / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    assert source.tokenize("longcat").input_id != before
    assert frozen.root == source_root / "cv-corpus-24.0-2025-12-05"
    assert frozen.tokenize("longcat").input_id == before
    dataset = cast(Any, frozen.load())
    try:
        assert dataset.spec.version == "24.0-2025-12-05"
    finally:
        dataset.close()


def test_quality_decisions_freeze_factory_when_newer_corpus_appears(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    _corpus(source_root, language="en", split="train")
    source = CommonVoice(root=source_root)
    decisions = source.quality_decisions()

    newer = source_root / "cv-corpus-25.0-2026-01-01" / "en"
    (newer / "clips").mkdir(parents=True)
    (newer / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    assert source.quality_decisions().input_id != decisions.input_id
    dataset = cast(Any, decisions.dataset_factory())
    try:
        assert dataset.spec.version == "24.0-2025-12-05"
        assert common_voice_module._input_id(dataset) == decisions.input_id
    finally:
        dataset.close()


def test_quality_decisions_project_the_full_physical_token_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        common_voice_module._CommonVoiceFactory,
        "__call__",
        lambda _self: _FilterIdentitySource(),
    )
    rule = FilterRule(
        "test-common-voice-quality",
        _AcceptFactory(),
        version="1",
        content_id="test-common-voice-quality-v1",
    )
    monkeypatch.setattr(common_voice_module, "speech_quality_rule", lambda: rule)
    source = CommonVoice(root=source_root).quality()

    status = CommonVoice(root=source_root).quality_decisions().produce(
        device="cpu",
        batch_size=1,
        commit_samples=2,
        write_workers=0,
    )
    selected = source.load()
    binding = source._tokenization_binding("longcat")
    token_input = binding.dataset_factory()
    selection_factory = binding.selection_factory
    assert selection_factory is not None
    token_selection = selection_factory()
    try:
        assert status.completed_samples == status.total_samples == 2
        assert len(selected) == len(token_selection) == len(token_input) == 2
        assert isinstance(selected, SampleIdentity)
        assert isinstance(token_selection, SampleIdentity)
        assert isinstance(token_input, SampleIdentity)
        assert (
            selected.sample_id(1)
            == token_selection.sample_id(1)
            == token_input.sample_id(1)
            == "identity-1"
        )
    finally:
        common_voice_module._close(selected)
        common_voice_module._close(token_selection)
        common_voice_module._close(token_input)


def test_tokenization_rejects_filter_without_stable_identity() -> None:
    rule = FilterRule("quality", lambda: lambda _sample: True)

    with pytest.raises(ValueError, match="version and content_id"):
        CommonVoice().filter(rule).tokenize("longcat").status()


def test_status_and_produce_use_tokenized_view_contract(
    cost_source,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr("anydataset.store.binding.ViewMaterializer", _FakeMaterializer)
    view = CommonVoice(root=source_root).tokenize(
        "longcat",
        root=tmp_path / "canonical",
    )

    status = view.status()
    output = view.produce(
        device=("cuda:0", "cuda:1"),
        batch_size=4,
        commit_samples=8,
        costs=cost_source(3, 4, 5, 6),
        max_batch_memory=12,
        write_workers=0,
    )

    assert status.completed_samples == 3
    status_materializer, produce_materializer = _FakeMaterializer.instances
    assert status_materializer.status_kwargs is not None
    assert produce_materializer.kwargs["batch_size"] == 4
    assert produce_materializer.kwargs["fragment_samples"] == 8
    assert tuple(produce_materializer.kwargs["costs"].get(i) for i in range(4)) == (3, 4, 5, 6)
    assert produce_materializer.kwargs["max_batch_memory"] == 12
    assert produce_materializer.kwargs["write_workers"] == 0
    assert produce_materializer.produce_kwargs is not None
    assert produce_materializer.produce_kwargs["device"] == ("cuda:0", "cuda:1")
    assert output.sealed


def test_status_uses_real_read_binding_without_source_or_provider_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "anytrain" or name.startswith("anytrain."):
            pytest.fail("Common Voice status must not import AnyTrain")
        return builtins_import(name, globals, locals, fromlist, level)

    source_root = _corpus(tmp_path / "source", language="en", split="train")
    dynamic_home = tmp_path / "dynamic"
    canonical = tmp_path / "canonical"
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))
    monkeypatch.setattr("builtins.__import__", guarded_import)
    monkeypatch.setattr(
        common_voice_module._CommonVoiceFactory,
        "__call__",
        lambda _self: pytest.fail("Common Voice status must not load the source"),
    )
    monkeypatch.setattr(
        PinnedAudioTokenizerFactory,
        "__call__",
        lambda _self, _device: pytest.fail(
            "Common Voice status must not construct the provider"
        ),
    )

    status = CommonVoice(root=source_root).tokenize(
        "longcat",
        root=canonical,
    ).status()

    assert status == MaterializationStatus(canonical, None, 0, False)
    assert not canonical.exists()
    assert not dynamic_home.exists()


def test_tokenizer_view_cli_forwards_multiple_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = MaterializationStatus(Path("/tokens"), 10, 4, False)
    view = _WorkflowView(expected)
    monkeypatch.setattr(
        CommonVoice,
        "tokenize",
        lambda _self, _tokenizer, *, root=None: view,
    )
    config = workflow.config_from_args(
        workflow.parse_args(
            [
                "produce",
                "longcat",
                "--devices",
                "cuda:0",
                "cuda:1",
                "--max-new-samples",
                "10",
            ]
        )
    )

    workflow.run(config)

    assert config.devices == ("cuda:0", "cuda:1")
    assert view.produce_kwargs is not None
    assert view.produce_kwargs["device"] == ("cuda:0", "cuda:1")
    assert view.produce_kwargs["max_new_samples"] == 10
    assert view.status_calls == 0


def test_tokenizer_view_costs_pin_one_source_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = _corpus(tmp_path / "source", language="en", split="train")
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    observed_roots: list[Path] = []

    def load_costs(
        _path: Path,
        *,
        source: CommonVoice,
        tokenizer: str,
    ) -> tuple[int, ...]:
        assert tokenizer == "bicodec"
        assert source.root is not None
        observed_roots.append(Path(source.root))
        return (7,)

    monkeypatch.setattr(workflow, "load_cost_sidecar", load_costs)
    config = workflow.config_from_args(
        workflow.parse_args(
            [
                "produce",
                "bicodec",
                "--source-root",
                str(source_root),
                "--costs-file",
                str(tmp_path / "costs.json"),
            ]
        )
    )
    pinned_root = source_root / "cv-corpus-24.0-2025-12-05"

    newer = source_root / "cv-corpus-25.0-2026-01-01" / "en"
    (newer / "clips").mkdir(parents=True)
    (newer / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )

    assert observed_roots == [pinned_root]
    assert config.source_root == pinned_root
    assert config.costs == (7,)
    assert cast(Any, config.view()).input_id == CommonVoice(
        root=pinned_root
    ).tokenize("bicodec").input_id
    assert cast(Any, config.view()).input_id != CommonVoice(
        root=source_root
    ).tokenize("bicodec").input_id


@pytest.mark.parametrize(
    "arguments",
    [
        ("--max-new-samples", "0"),
        ("--max-shard-samples", "0"),
        ("--batch-size", "0"),
        ("--commit-samples", "-1"),
        ("--max-batch-memory", "0"),
        ("--num-workers", "-1"),
        ("--prefetch-factor", "0"),
        ("--write-workers", "-1"),
        ("--write-prefetch", "0"),
    ],
)
def test_tokenizer_view_cli_rejects_invalid_numeric_options(
    arguments: tuple[str, str],
) -> None:
    with pytest.raises(SystemExit):
        workflow.parse_args(["produce", "longcat", *arguments])


def test_tokenizer_view_cli_defaults_to_auto_device() -> None:
    config = workflow.config_from_args(
        workflow.parse_args(["produce", "longcat"])
    )

    assert config.devices == "auto"
    assert config.language == "en"


def test_tokenizer_view_cli_selects_language() -> None:
    config = workflow.config_from_args(
        workflow.parse_args(["status", "longcat", "--language", "zh-CN"])
    )

    assert config.language == "zh-CN"


def test_tokenizer_view_cli_status_is_model_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = MaterializationStatus(
        output_dir=Path("/tokenized/longcat/train"),
        expected_samples=10,
        completed_samples=4,
        sealed=False,
    )
    view = _WorkflowView(expected)
    monkeypatch.setattr(
        CommonVoice,
        "tokenize",
        lambda _self, _tokenizer, *, root=None: view,
    )
    config = workflow.config_from_args(workflow.parse_args(["status", "longcat"]))

    summary = workflow.run(config)

    assert summary == {
        "tokenizer": "longcat",
        "language": "en",
        "split": "train",
        "output_dir": "/tokenized/longcat/train",
        "expected_samples": 10,
        "completed_samples": 4,
        "pending_samples": 6,
        "sealed": False,
    }
    assert view.produce_kwargs is None


def test_longcat_job_calls_tokenizer_entry_and_preserves_arguments() -> None:
    script = Path("jobs/common_voice/tokenizer/longcat.sh").read_text(encoding="utf-8")

    assert "-m scripts.common_voice.tokenizer_view produce longcat" in script
    assert "--batch-size 8" in script
    assert "--num-workers 8" in script
    assert "--prefetch-factor 2" in script
    assert "COMMON_VOICE_LONGCAT_" not in script
    assert '"$@"' in script


def test_legacy_common_voice_entrances_are_not_exported() -> None:
    assert common_voice_module.__all__ == [
        "CommonVoice",
        "DEFAULT_LANGUAGE",
        "dataset_root",
        "longcat_duration_rule",
    ]
    assert not hasattr(common_voice_module, "common_voice")
    assert not hasattr(common_voice_module, "Codec")
    assert not hasattr(common_voice_module, "CodecView")
    assert not hasattr(common_voice_module, "codec")


def _corpus(root: Path, *, language: str, split: str) -> Path:
    corpus = root / "cv-corpus-24.0-2025-12-05" / language
    (corpus / "clips").mkdir(parents=True)
    (corpus / f"{split}.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\t"
        "up_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )
    return root
