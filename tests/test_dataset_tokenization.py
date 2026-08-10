from __future__ import annotations

import pickle
from builtins import __import__ as builtins_import
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.store import DatasetWriter, MaterializationStatus
from anydataset.types import (
    AudioReq,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextReq,
    TextView,
)

from zhuyin.datasets._audio_tokenizers import BICODEC, GLM4, LONGCAT, audio_tokenizer
from zhuyin.datasets._tokenization import (
    AudioTokenizerSpec,
    PinnedAudioTokenizerFactory,
    TokenizationBinding,
    TokenizedView,
    staging_dir,
)


def test_shared_audio_tokenizer_registry_pins_supported_contracts() -> None:
    assert audio_tokenizer("bicodec") is BICODEC
    assert audio_tokenizer("glm4") is GLM4
    assert audio_tokenizer("longcat") is LONGCAT
    assert BICODEC.output is AudioView.BICODEC
    assert GLM4.output is AudioView.GLM4
    assert LONGCAT.output is AudioView.LONGCAT
    assert GLM4.revision == (
        "a5f2404e63c84e92f5238908e1706316324ebafa"
        "+anytrain-batched-chunked-v1"
    )
    assert GLM4.implementation_id == "anytrain-glm4-chunked-padded-batch-v2"
    assert GLM4.provider_id != replace(GLM4, implementation_id=None).provider_id


@dataclass(frozen=True)
class _DatasetFactory:
    value: str = "dataset"

    def __call__(self) -> str:
        return self.value


@dataclass(frozen=True)
class _InputIdFactory:
    prefix: str = "source-v1"

    def __call__(self, dataset: object) -> str:
        return f"{self.prefix}:{dataset}"


@dataclass(frozen=True)
class _ProviderFactory:
    name: str = "longcat"

    def __call__(self, device: str) -> tuple[str, str]:
        return self.name, device


@dataclass(frozen=True)
class _FailDatasetFactory:
    def __call__(self) -> object:
        raise AssertionError("ready store must not construct the source dataset")


@dataclass(frozen=True)
class _FailProviderFactory:
    def __call__(self, _device: str) -> object:
        raise AssertionError("ready store must not construct the tokenizer provider")


@dataclass(frozen=True)
class _Source:
    binding: TokenizationBinding

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> TokenizationBinding:
        if tokenizer != "longcat":
            raise ValueError(f"unsupported tokenizer: {tokenizer}")
        if root is not None:
            return TokenizationBinding(
                output_dir=root,
                staging_dir=staging_dir(self.binding.staging_dir, custom_root=root),
                split=self.binding.split,
                dataset_id=self.binding.dataset_id,
                dataset_factory=self.binding.dataset_factory,
                input_id=self.binding.input_id,
                input_id_factory=self.binding.input_id_factory,
                selection_factory=self.binding.selection_factory,
                provider_factory=self.binding.provider_factory,
                provider_id=self.binding.provider_id,
                output=self.binding.output,
                keep_schema=self.binding.keep_schema,
                schema=self.binding.schema,
            )
        return self.binding


class _FakeMaterializer:
    instances: list[_FakeMaterializer] = []
    produce_result: MaterializationStatus | None = None

    def __init__(self, output_dir: str | Path, **kwargs: Any) -> None:
        self.output_dir = Path(output_dir)
        self.kwargs = kwargs
        self.open_kwargs: dict[str, Any] | None = None
        self.status_kwargs: dict[str, Any] | None = None
        self.produce_kwargs: dict[str, Any] | None = None
        self.instances.append(self)

    def open(self, **kwargs: Any) -> object:
        self.open_kwargs = kwargs
        return _OPENED

    def status(self, **kwargs: Any) -> MaterializationStatus:
        self.status_kwargs = kwargs
        return MaterializationStatus(
            output_dir=self.output_dir,
            expected_samples=9,
            completed_samples=4,
            sealed=False,
        )

    def produce(self, **kwargs: Any) -> MaterializationStatus:
        self.produce_kwargs = kwargs
        if self.produce_result is not None:
            return self.produce_result
        return MaterializationStatus(self.output_dir, 9, 9, True)


_OPENED = object()


@pytest.fixture(autouse=True)
def _clear_materializers() -> None:
    _FakeMaterializer.instances.clear()
    _FakeMaterializer.produce_result = None


def test_tokenized_view_builds_complete_materializer_contract_lazily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = _binding(tmp_path)
    view = TokenizedView(_Source(binding), "longcat")
    monkeypatch.setattr("anydataset.store.ViewMaterializer", _FakeMaterializer)

    opened = view.load()

    assert opened is _OPENED
    materializer = _FakeMaterializer.instances[0]
    assert materializer.output_dir == binding.output_dir
    assert materializer.kwargs == {
        "staging_dir": binding.staging_dir,
        "split": "train",
        "dataset_id": "train",
        "keep_schema": binding.keep_schema,
        "input_id": None,
        "input_id_factory": binding.input_id_factory,
        "provider_id": "audio-tokenizer-v1:test",
        "output": AudioView.LONGCAT,
        "schema": binding.schema,
    }
    assert materializer.open_kwargs == {
        "dataset_factory": binding.dataset_factory,
        "selection_factory": None,
    }


def test_tokenized_view_passes_exact_canonical_root_override_to_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "custom/canonical"
    input_id = "wmt19-base-selection-v1:fixed"
    view = TokenizedView(
        _Source(_binding(tmp_path, input_id=input_id)),
        "longcat",
        root=custom,
    )
    monkeypatch.setattr("anydataset.store.ViewMaterializer", _FakeMaterializer)

    view.load()

    materializer = _FakeMaterializer.instances[0]
    assert materializer.output_dir == custom
    assert materializer.kwargs["staging_dir"].parent == tmp_path / "staging"
    assert materializer.kwargs["staging_dir"].name.startswith("root-")
    assert materializer.kwargs["input_id"] == input_id
    assert materializer.kwargs["input_id_factory"] is None


def test_explicit_input_id_validates_ready_store_without_source_or_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    input_id = "wmt19-base-selection-v1:published"
    binding = _ready_binding(tmp_path, input_id=input_id)
    view = TokenizedView(_Source(binding), "longcat")
    materializer = view._materializer(binding)
    output_id = materializer._output_id
    assert output_id is not None
    DatasetWriter(
        binding.output_dir,
        dataset_id=binding.dataset_id,
        split="train",
        provenance={
            "input_id": input_id,
            "provider_id": binding.provider_id,
            "output_id": output_id,
        },
    ).write(
        [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "hello"},
                    meta={},
                )
            }
        ]
    )

    dataset = cast(Any, view.load())
    try:
        assert dataset[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT] == "hello"
    finally:
        dataset.close()

    mismatched = TokenizedView(
        _Source(_ready_binding(tmp_path, input_id="wmt19-base-selection-v1:other")),
        "longcat",
    )
    with pytest.raises(ValueError, match="input_id does not match"):
        mismatched.load()


def test_binding_requires_exactly_one_input_identity(tmp_path: Path) -> None:
    values = _binding_values(tmp_path)

    with pytest.raises(ValueError, match="requires input_id or input_id_factory"):
        TokenizationBinding(**values)
    with pytest.raises(ValueError, match="mutually exclusive"):
        TokenizationBinding(
            **values,
            input_id="fixed",
            input_id_factory=_InputIdFactory(),
        )


def test_status_and_produce_share_binding_and_forward_execution_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = _binding(tmp_path)
    view = TokenizedView(_Source(binding), "longcat")
    monkeypatch.setattr("anydataset.store.ViewMaterializer", _FakeMaterializer)

    status = view.status()
    output = view.produce(
        device="cuda:0",
        max_new_samples=16,
        max_shard_samples=64,
        batch_size=4,
        commit_samples=8,
        num_workers=2,
        prefetch_factor=3,
        write_workers=0,
        write_prefetch=5,
    )

    assert (status.expected_samples, status.completed_samples, status.sealed) == (9, 4, False)
    status_materializer, produce_materializer = _FakeMaterializer.instances
    assert status_materializer.status_kwargs == {
        "dataset_factory": binding.dataset_factory,
    }
    assert produce_materializer.kwargs["max_shard_samples"] == 64
    assert produce_materializer.kwargs["batch_size"] == 4
    assert produce_materializer.kwargs["fragment_samples"] == 8
    assert produce_materializer.kwargs["num_workers"] == 2
    assert produce_materializer.kwargs["prefetch_factor"] == 3
    assert produce_materializer.kwargs["write_workers"] == 0
    assert produce_materializer.kwargs["write_prefetch"] == 5
    assert produce_materializer.produce_kwargs == {
        "dataset_factory": binding.dataset_factory,
        "provider_factory": binding.provider_factory,
        "device": "cuda:0",
        "max_new_samples": 16,
    }
    assert output.sealed


def test_produce_reports_incomplete_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = TokenizedView(_Source(_binding(tmp_path)), "longcat")
    monkeypatch.setattr("anydataset.store.ViewMaterializer", _FakeMaterializer)
    _FakeMaterializer.produce_result = MaterializationStatus(
        output_dir=tmp_path / "canonical",
        expected_samples=12,
        completed_samples=7,
        sealed=False,
    )

    status = view.produce()
    assert (status.completed_samples, status.expected_samples, status.sealed) == (7, 12, False)


def test_binding_and_factories_are_frozen_and_pickle_safe(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    view = TokenizedView(_Source(binding), "longcat")

    restored = pickle.loads(pickle.dumps(view))

    assert restored == view
    assert restored.source.binding.dataset_factory() == "dataset"
    with pytest.raises(FrozenInstanceError):
        binding.provider_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        view.tokenizer = "changed"  # type: ignore[misc]


def test_pinned_audio_tokenizer_identity_is_global_lazy_and_pickle_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name.startswith("anytrain"):
            pytest.fail("descriptor construction and provider_id must not import AnyTrain")
        return builtins_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", guarded_import)

    factory = _longcat_factory()
    restored = pickle.loads(pickle.dumps(factory))

    assert restored == factory
    assert restored.provider_id == factory.provider_id
    assert factory.provider_id.startswith("audio-tokenizer-v1:")
    assert "common_voice" not in factory.provider_id
    assert "wmt19" not in factory.provider_id


def test_pinned_audio_tokenizer_factory_validates_then_wraps_anytrain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anytrain.audio.codec as codec_registry

    loaded = object()
    monkeypatch.setattr(
        codec_registry,
        "audio_backend_identity",
        lambda _preset: SimpleNamespace(
            preset="longcat",
            artifact="meituan-longcat/LongCat-Audio-Codec",
            revision="5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
        ),
    )
    monkeypatch.setattr(
        codec_registry,
        "audio_spec",
        lambda _preset: SimpleNamespace(
            names=("semantic", "rvq_0", "rvq_1", "rvq_2"),
            vocab_sizes=(8192, 8100, 8100, 8100),
            sample_rate=16_000,
            frame_rates=(16_000 / 960,) * 4,
        ),
    )
    monkeypatch.setattr(
        codec_registry,
        "load_audio_tokenizer",
        lambda preset, *, device: (loaded, preset, device),
    )
    monkeypatch.setattr(
        "anydataset.provider.AudioTokenizerProvider",
        lambda tokenizer, output: (tokenizer, output),
    )

    provider = _longcat_factory()("cuda:3")

    assert provider == ((loaded, "longcat", "cuda:3"), AudioView.LONGCAT)


def test_pinned_audio_tokenizer_rejects_registry_drift_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anytrain.audio.codec as codec_registry

    monkeypatch.setattr(
        codec_registry,
        "audio_backend_identity",
        lambda _preset: SimpleNamespace(
            preset="longcat",
            artifact="different",
            revision="different",
        ),
    )
    monkeypatch.setattr(
        codec_registry,
        "load_audio_tokenizer",
        lambda *_args, **_kwargs: pytest.fail("identity drift must fail before loading"),
    )

    with pytest.raises(RuntimeError, match="identity does not match"):
        _longcat_factory()("cpu")


def test_custom_roots_use_stable_isolated_staging_slots(tmp_path: Path) -> None:
    base = tmp_path / "dynamic/materialize/longcat/train"

    default = staging_dir(base)
    first = staging_dir(base, custom_root=tmp_path / "first")
    first_again = staging_dir(base, custom_root=tmp_path / "first")
    second = staging_dir(base, custom_root=tmp_path / "second")

    assert default == base
    assert first.parent == base
    assert first.name.startswith("root-")
    assert len(first.name.removeprefix("root-")) == 16
    assert first == first_again
    assert first != second


@pytest.mark.parametrize("tokenizer", ["", 1, None])
def test_tokenized_view_requires_a_named_tokenizer(
    tmp_path: Path,
    tokenizer: object,
) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        TokenizedView(_Source(_binding(tmp_path)), tokenizer)  # type: ignore[arg-type]


def _binding(
    tmp_path: Path,
    *,
    input_id: str | None = None,
) -> TokenizationBinding:
    values = _binding_values(tmp_path)
    return TokenizationBinding(
        **values,
        input_id=input_id,
        input_id_factory=None if input_id is not None else _InputIdFactory(),
    )


def _binding_values(tmp_path: Path) -> dict[str, Any]:
    keep_schema = {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset(),
            meta=frozenset(),
        )
    }
    schema = {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({AudioView.LONGCAT}),
            meta=frozenset(),
        )
    }
    return {
        "output_dir": tmp_path / "canonical",
        "staging_dir": tmp_path / "staging",
        "split": "train",
        "dataset_id": "train",
        "dataset_factory": _DatasetFactory(),
        "provider_factory": _ProviderFactory(),
        "provider_id": "audio-tokenizer-v1:test",
        "output": AudioView.LONGCAT,
        "keep_schema": keep_schema,
        "schema": schema,
    }


def _ready_binding(tmp_path: Path, *, input_id: str) -> TokenizationBinding:
    schema = {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset(),
        )
    }
    return TokenizationBinding(
        output_dir=tmp_path / "ready-canonical",
        staging_dir=tmp_path / "ready-staging",
        split="train",
        dataset_id="train",
        dataset_factory=_FailDatasetFactory(),
        provider_factory=_FailProviderFactory(),
        provider_id="audio-tokenizer-v1:ready-test",
        output=TextView.TEXT,
        keep_schema=None,
        schema=schema,
        input_id=input_id,
    )


def _longcat_factory() -> PinnedAudioTokenizerFactory:
    return PinnedAudioTokenizerFactory(
        preset="longcat",
        artifact="meituan-longcat/LongCat-Audio-Codec",
        revision="5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
        spec=AudioTokenizerSpec(
            view="longcat",
            names=("semantic", "rvq_0", "rvq_1", "rvq_2"),
            vocab_sizes=(8192, 8100, 8100, 8100),
            sample_rate=16_000,
            frame_rates=(16_000 / 960,) * 4,
        ),
        output=AudioView.LONGCAT,
    )
