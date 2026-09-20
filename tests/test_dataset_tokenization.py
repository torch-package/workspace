from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset import FilterRule
from anydataset.filter import DecisionSource
from anydataset.provider import AudioTokenizerSpec
from anydataset.store import (
    DatasetWriter,
    MaterializationStatus,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.types import (
    AudioReq,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextReq,
    TextView,
)

from zhuyin import _model_factories
from zhuyin._audio_tokenizer_bindings import (
    audio_tokenizer_binding,
    audio_tokenizer_names,
)
from zhuyin._audio_tokenizer_runtime import RegistryAudioTokenizerFactory
from zhuyin.datasets import _tokenization as tokenization_module
from zhuyin.datasets._tokenization import TokenizedView, staging_dir

_PROVIDER_IDS = {
    "bicodec": (
        "audio-tokenizer-v1:bf8d62dd2a2b986c1a993adea2f33991186f5e3c5804080c010c54314322a224"
    ),
    "dac": ("audio-tokenizer-v1:35b6c5feb511024ea36404efa45185c10f2c08cd7b1fda50fa389e10d00ad6e9"),
    "glm4": ("audio-tokenizer-v1:87beb6a619005ca8d982744355b30f1c71703b47fec3d7c73dfd07432553a4c6"),
    "longcat": (
        "audio-tokenizer-v1:f15d0c9a6632329845554b77a84c633d752121930e6888565e50087c3f9f9bd7"
    ),
}


def test_workspace_audio_tokenizer_allowlist_pins_shared_contracts() -> None:
    assert audio_tokenizer_names() == ("bicodec", "dac", "glm4", "longcat")

    bindings = {name: audio_tokenizer_binding(name) for name in audio_tokenizer_names()}
    assert {name: binding.provider_id for name, binding in bindings.items()} == (_PROVIDER_IDS)
    assert bindings["bicodec"].output is AudioView.BICODEC
    assert bindings["dac"].output is AudioView.DAC
    assert bindings["glm4"].output is AudioView.GLM4
    assert bindings["longcat"].output is AudioView.LONGCAT
    assert bindings["bicodec"].spec.streams[1].fixed_units == 32
    assert bindings["dac"].spec.sample_rate == 44_100
    assert tuple(stream.name for stream in bindings["dac"].spec.streams) == tuple(
        f"rvq_{index}" for index in range(9)
    )
    assert {stream.vocab_size for stream in bindings["dac"].spec.streams} == {1024}
    assert bindings["glm4"].implementation_id == ("anytrain-glm4-chunked-padded-batch-v2")


def test_workspace_bindings_match_real_anytrain_structured_specs() -> None:
    from anytrain.audio.codec import audio_spec

    for name in audio_tokenizer_names():
        binding = audio_tokenizer_binding(name)
        assert AudioTokenizerSpec.from_code_spec(audio_spec(name)) == binding.spec


def test_binding_lookup_and_identity_do_not_import_anytrain() -> None:
    code = """
import json
import sys
from zhuyin._audio_tokenizer_bindings import (
    audio_tokenizer_binding,
    audio_tokenizer_names,
)
result = {
    'ids': {name: audio_tokenizer_binding(name).provider_id for name in audio_tokenizer_names()},
    'loaded': any(name == 'anytrain' or name.startswith('anytrain.') for name in sys.modules),
}
print(json.dumps(result, sort_keys=True))
"""

    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", code],
            env=environment,
            text=True,
        )
    )

    assert result == {"ids": _PROVIDER_IDS, "loaded": False}


@pytest.mark.parametrize("name", ["", "unknown"])
def test_binding_lookup_rejects_names_outside_workspace_allowlist(name: str) -> None:
    with pytest.raises(
        ValueError,
        match="available tokenizers: bicodec, dac, glm4, longcat",
    ):
        audio_tokenizer_binding(name)


def test_binding_lookup_requires_a_string() -> None:
    with pytest.raises(TypeError, match="must be a string"):
        audio_tokenizer_binding(1)  # type: ignore[arg-type]


@dataclass
class _RecordingBinding:
    access: MaterializedViewAccess = MaterializedViewAccess.READ
    provider_factory: object = None
    input_id: str | None = "tokenized-input-v1"
    output_dir: str | Path = "/nonexistent-tokenized-store"
    opened: int = 0
    live_calls: list[tuple[float | None, float]] = field(default_factory=list)
    status_calls: int = 0
    produce_calls: list[
        tuple[
            object,
            ViewMaterializationOptions,
            str | tuple[str, ...],
            int | None,
        ]
    ] = field(default_factory=list)

    def open(self) -> object:
        self.opened += 1
        return _OPENED

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> object:
        self.live_calls.append((timeout, poll_interval))
        return _OPENED_LIVE

    def status(self) -> MaterializationStatus:
        self.status_calls += 1
        return MaterializationStatus(Path("/tokens"), 9, 4, False)

    def produce(
        self,
        options: ViewMaterializationOptions,
        *,
        device: str | tuple[str, ...],
        max_new_samples: int | None,
    ) -> MaterializationStatus:
        self.produce_calls.append((self.provider_factory, options, device, max_new_samples))
        return MaterializationStatus(Path("/tokens"), 9, 9, True)


@dataclass
class _RecordingSource:
    binding: _RecordingBinding
    requests: list[tuple[str, str | Path | None]]
    source_identity: DecisionSource | None = None

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        self.requests.append((tokenizer, root))
        return cast(MaterializedViewBinding, self.binding)

    def decision_source(self) -> DecisionSource:
        """Return the resource-owned identity the filtered reads must pin."""

        if self.source_identity is None:
            raise RuntimeError("recording source has no decision identity")
        return self.source_identity


_OPENED = object()
_OPENED_LIVE = object()


def test_tokenized_view_delegates_shared_binding_and_execution_options(
    cost_source,
    tmp_path: Path,
) -> None:
    binding = _RecordingBinding()
    source = _RecordingSource(binding, [])
    root = tmp_path / "tokens"
    view = TokenizedView(source, "longcat", root=root)

    assert view.load() is _OPENED
    status = view.status()
    produced = view.produce(
        device=("cuda:0", "cuda:1"),
        max_new_samples=16,
        max_shard_samples=64,
        batch_size=4,
        commit_samples=8,
        costs=cost_source(3, 4, 5),
        max_batch_memory=12,
        num_workers=2,
        prefetch_factor=3,
        write_workers=0,
        write_prefetch=5,
    )

    assert source.requests == [("longcat", root)] * 3
    assert binding.opened == 1
    assert binding.status_calls == 1
    assert (status.completed_samples, produced.sealed) == (4, True)
    assert len(binding.produce_calls) == 1
    provider_factory, options, device, max_new_samples = binding.produce_calls[0]
    assert cast(Any, provider_factory).descriptor is audio_tokenizer_binding("longcat")
    assert device == ("cuda:0", "cuda:1")
    assert max_new_samples == 16
    assert options.max_shard_samples == 64
    assert options.batch_size == 4
    assert options.fragment_samples == 8
    assert options.costs is not None
    assert tuple(options.costs.get(i) for i in range(3)) == (3, 4, 5)
    assert options.max_batch_memory == 12
    assert options.num_workers == 2
    assert options.prefetch_factor == 3
    assert options.write_workers == 0
    assert options.write_prefetch == 5


@pytest.mark.parametrize("name", ["bicodec", "dac", "glm4", "longcat"])
def test_audio_tokenizer_factories_bind_published_semantics(name: str) -> None:
    descriptor = audio_tokenizer_binding(name)
    factory = _model_factories.audio_tokenizer_factory(name)

    assert cast(Any, factory).descriptor is descriptor


def test_dac_factory_delegates_assets_to_the_anytrain_registry() -> None:
    factory = _model_factories.audio_tokenizer_factory("dac")

    assert isinstance(factory, RegistryAudioTokenizerFactory)
    assert factory.descriptor is audio_tokenizer_binding("dac")


def test_tokenized_view_load_and_status_do_not_resolve_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = _RecordingBinding()
    view = TokenizedView(_RecordingSource(binding, []), "longcat")

    monkeypatch.setattr(
        tokenization_module,
        "resolve_devices",
        lambda *_args, **_kwargs: pytest.fail("read operations must not resolve devices"),
    )

    assert view.load() is _OPENED
    assert view.status().completed_samples == 4
    assert binding.opened == 1
    assert binding.status_calls == 1


def test_tokenized_view_exposes_fixed_epoch_and_growing_readers() -> None:
    binding = _RecordingBinding()
    source = _RecordingSource(binding, [])
    view = TokenizedView(source, "longcat")

    assert view.open() is _OPENED
    assert view.load() is _OPENED
    assert view.open_live(timeout=3.0, poll_interval=0.25) is _OPENED_LIVE

    assert source.requests == [("longcat", None)] * 3
    assert binding.opened == 2
    assert binding.live_calls == [(3.0, 0.25)]


def test_tokenized_view_produce_freezes_auto_devices_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        calls.append(devices)
        return ("cuda:0", "cuda:1")

    monkeypatch.setattr(tokenization_module, "resolve_devices", resolve_devices)
    binding = _RecordingBinding()
    view = TokenizedView(_RecordingSource(binding, []), "longcat")

    view.produce(device="auto", max_new_samples=1)

    assert calls == ["auto"]
    assert len(binding.produce_calls) == 1
    provider_factory, _options, devices, _limit = binding.produce_calls[0]
    assert cast(Any, provider_factory).descriptor is audio_tokenizer_binding("longcat")
    assert devices == ("cuda:0", "cuda:1")


def test_longcat_runtime_cache_keeps_artifact_immutable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhuyin._audio_tokenizer_runtime import _longcat_runtime_dir
    from zhuyin.models import LONGCAT_AUDIO_CODEC

    artifact = tmp_path / "artifact"
    checkpoints = artifact / "ckpts"
    checkpoints.mkdir(parents=True)
    checkpoints.joinpath("encoder.pt").write_bytes(b"weights")
    runtime_home = tmp_path / "runtime"
    monkeypatch.setenv("ANYTRAIN_HOME", str(runtime_home))

    first = _longcat_runtime_dir(artifact, LONGCAT_AUDIO_CODEC)
    repeated = _longcat_runtime_dir(artifact, LONGCAT_AUDIO_CODEC)

    assert first == repeated
    assert first.is_relative_to(runtime_home / "workspace-model-runtime")
    assert first.joinpath("ckpts").is_symlink()
    assert first.joinpath("ckpts").resolve() == checkpoints.resolve()
    assert sorted(path.name for path in artifact.iterdir()) == ["ckpts"]


def test_tokenized_view_uses_shared_filter_pipeline(tmp_path: Path) -> None:
    binding = _RecordingBinding()
    source = _RecordingSource(binding, [])
    rule = FilterRule(
        "token-quality",
        lambda: lambda _sample: True,
        version="v1",
        content_id="token-quality-v1",
    )

    filtered = TokenizedView(source, "longcat", root=tmp_path).filter(
        rule,
        labels=("accept", "review"),
    )

    assert len(filtered.filters.stages) == 1
    assert filtered.filters.stages[0].rule is rule
    assert filtered.filters.stages[0].labels == ("accept", "review")


def _token_rule() -> FilterRule:
    return FilterRule(
        "token-quality",
        lambda: lambda _sample: True,
        version="v1",
        content_id="token-quality-v1",
    )


def test_tokenized_view_filtered_readers_pin_input_and_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = DecisionSource(type="dataset", catalog_id="raw-input-v1")
    view = TokenizedView(
        _RecordingSource(_RecordingBinding(), [], source_identity=identity), "longcat"
    ).filter(_token_rule())
    opened = object()
    live = object()
    bound: list[Any] = []

    def fake_open(self: Any) -> object:
        bound.append(self)
        return opened

    def fake_open_live(
        self: Any,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> object:
        bound.append((self, timeout, poll_interval))
        return live

    monkeypatch.setattr(
        "anydataset.filter.pipeline.BoundFilterPipeline.open",
        fake_open,
    )
    monkeypatch.setattr(
        "anydataset.filter.pipeline.BoundFilterPipeline.open_live",
        fake_open_live,
    )

    assert view.open() is opened
    assert view.open_live(timeout=3.0, poll_interval=0.25) is live
    assert bound[0].input_id == "tokenized-input-v1"
    assert bound[0].source is identity
    assert bound[1][0].input_id == "tokenized-input-v1"
    assert bound[1][0].source is identity
    assert bound[1][1:] == (3.0, 0.25)


def test_tokenized_view_filter_decisions_pins_input_and_source() -> None:
    identity = DecisionSource(type="dataset", catalog_id="raw-input-v1")
    view = TokenizedView(
        _RecordingSource(_RecordingBinding(), [], source_identity=identity), "longcat"
    )

    decisions = view.filter_decisions(_token_rule())

    assert decisions.input_id == "tokenized-input-v1"
    assert decisions.source is identity


def test_tokenized_view_exposes_materialization_root() -> None:
    view = TokenizedView(_RecordingSource(_RecordingBinding(), []), "longcat")

    assert view.output_dir == Path("/nonexistent-tokenized-store")


def test_explicit_input_id_opens_ready_store_without_source_or_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    input_id = "wmt19-base-selection-v1:published"
    binding = _ready_binding(tmp_path, input_id=input_id)
    materializer = ViewMaterializer(
        binding.output_dir,
        split=binding.split,
        dataset_id=binding.dataset_id,
        input_id=binding.input_id,
        provider_id=binding.provider_id,
        output=binding.output,
        schema=binding.schema,
    )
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
    view = TokenizedView(_ReadySource(binding), "longcat")

    dataset = cast(Any, view.load())
    try:
        assert dataset[0][Role.DEFAULT, Modality.TEXT].views[TextView.TEXT] == "hello"
    finally:
        dataset.close()

    mismatched = TokenizedView(
        _ReadySource(_ready_binding(tmp_path, input_id="wmt19-base-selection-v1:other")),
        "longcat",
    )
    with pytest.raises(ValueError, match="input_id expected .* observed"):
        mismatched.load()


def test_binding_and_tokenized_view_are_frozen_and_pickle_safe(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    view = TokenizedView(_ReadySource(binding), "longcat")

    restored = pickle.loads(pickle.dumps(view))

    assert restored == view
    with pytest.raises(FrozenInstanceError):
        binding.provider_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        view.tokenizer = "changed"  # type: ignore[misc]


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
        TokenizedView(_ReadySource(_binding(tmp_path)), tokenizer)  # type: ignore[arg-type]


@dataclass(frozen=True)
class _DatasetFactory:
    def __call__(self) -> str:
        return "dataset"


@dataclass(frozen=True)
class _ProviderFactory:
    def __call__(self, device: str) -> tuple[str, str]:
        return "longcat", device


@dataclass(frozen=True)
class _FailDatasetFactory:
    def __call__(self) -> object:
        raise AssertionError("ready store must not construct the source dataset")


@dataclass(frozen=True)
class _FailProviderFactory:
    def __call__(self, _device: str) -> object:
        raise AssertionError("ready store must not construct the tokenizer provider")


@dataclass(frozen=True)
class _ReadySource:
    binding: MaterializedViewBinding

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        del root
        if tokenizer != "longcat":
            raise ValueError(f"unsupported tokenizer: {tokenizer}")
        return self.binding


def _binding(tmp_path: Path) -> MaterializedViewBinding:
    return MaterializedViewBinding(
        output_dir=tmp_path / "canonical",
        access=MaterializedViewAccess.READ,
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="train",
        dataset_factory=_DatasetFactory(),
        provider_id="audio-tokenizer-v1:test",
        output=AudioView.LONGCAT,
        keep_schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset(),
                meta=frozenset(),
            )
        },
        schema={
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.LONGCAT}),
                meta=frozenset(),
            )
        },
        input_id="source-v1:test",
    )


def _ready_binding(tmp_path: Path, *, input_id: str) -> MaterializedViewBinding:
    return MaterializedViewBinding(
        output_dir=tmp_path / "ready-canonical",
        access=MaterializedViewAccess.READ,
        staging_dir=tmp_path / "ready-staging",
        split="train",
        dataset_id="train",
        dataset_factory=_FailDatasetFactory(),
        provider_id="audio-tokenizer-v1:ready-test",
        output=TextView.TEXT,
        schema={
            (Role.DEFAULT, Modality.TEXT): TextReq(
                views=frozenset({TextView.TEXT}),
                meta=frozenset(),
            )
        },
        input_id=input_id,
    )
