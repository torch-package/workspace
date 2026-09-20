from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from anydataset.filter import FilterPipeline
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
)
from torch import Tensor, nn

from scripts.emilia.pre_vq_targets import produce
from zhuyin.datasets.emilia import Emilia
from zhuyin.datasets.emilia_pre_vq import EmiliaPreVQTargets
from zhuyin.tokenizers.glm4_pre_vq import (
    DeterminismReport,
    EncoderPrefix,
    GLM4PreVQTokenizer,
    PaddedPreVQTargets,
)


def vector_quantize(inputs: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    flattened = inputs.reshape(-1, codebook.shape[1])
    distances = (codebook**2).sum(dim=1) + (flattened**2).sum(dim=1, keepdim=True)
    distances = distances - 2.0 * flattened @ codebook.t()
    ids = distances.argmin(dim=1)
    return codebook[ids].view_as(inputs), ids, distances


class _GateModel(nn.Module):
    pass


class _Dataset:
    def __init__(self, samples: list[dict[Any, Any]]) -> None:
        self.samples = samples
        self.spec = SimpleNamespace(id="test-emilia-waveform")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[Any, Any]:
        return self.samples[index]

    @staticmethod
    def sample_id(index: int) -> str:
        return f"sample-{index}"

    def close(self) -> None:
        pass


class _TokenizedView:
    def __init__(self, dataset: _Dataset, *, sealed: bool = True) -> None:
        self._dataset = dataset
        self._sealed = sealed
        self.output_dir = "/tmp/emilia-bicodec"

    def load(self) -> _Dataset:
        return self._dataset

    def open_live(self, *, timeout: float | None = None, poll_interval: float = 0.1) -> _Dataset:
        dataset = self._dataset
        dataset.catalog_sealed = self._sealed  # type: ignore[attr-defined]
        dataset.sealed = self._sealed  # type: ignore[attr-defined]
        return dataset

    def status(self) -> SimpleNamespace:
        return SimpleNamespace(
            output_dir=self.output_dir,
            completed_samples=len(self._dataset),
            sealed=self._sealed,
        )


@dataclass
class _EmiliaStub:
    """Stand-in for the Emilia dataclass resource; ``replace()`` must work on it."""

    waveform: _Dataset
    bicodec: _Dataset
    split: str = "train"
    language_name: str = "en"
    subset: str = "emilia"
    revision: str | None = None
    filters: FilterPipeline = field(default_factory=FilterPipeline)

    def load(self) -> _Dataset:
        return self.waveform

    def _load_dataset(self, transforms: object = None) -> _Dataset:
        return self.waveform

    def tokenize(self, tokenizer: str, *, root: object = None) -> _TokenizedView:
        if tokenizer != "bicodec":
            raise ValueError(tokenizer)
        return _TokenizedView(self.bicodec)


class _Tokenizer:
    feature_dim = 1280
    verify_forward_tokens = True

    def __init__(self) -> None:
        self.codebook = torch.stack(
            (torch.zeros(1280), torch.ones(1280)),
            dim=0,
        )
        self.backend = SimpleNamespace(model=_GateModel())
        self.backend.model.config = SimpleNamespace(
            quantize_position=1,
            pooling_position=1,
            pooling_kernel_size=4,
        )

    def verify_determinism(self, *_: Any, tolerance: float) -> DeterminismReport:
        return DeterminismReport(0.0, True, True, tolerance)

    def extract_padded(self, audio: Tensor, _: int, lengths: Tensor) -> PaddedPreVQTargets:
        batch = audio.shape[0]
        features = self.codebook[torch.arange(batch) % 2].unsqueeze(1).repeat(1, 2, 1)
        ids = (torch.arange(batch) % 2).unsqueeze(1).repeat(1, 2)
        return PaddedPreVQTargets(
            target_features=features,
            target_ids=ids,
            target_lengths=torch.full((batch,), 2, dtype=torch.long),
        )

    def extract_prefix(
        self,
        audio: Tensor,
        sample_rate: int,
        lengths: Tensor,
        *,
        layer_ids: Sequence[int],
        storage_device: torch.device | str | None = None,
        timing: MutableMapping[str, float] | None = None,
    ) -> EncoderPrefix:
        targets = self.extract_padded(audio, sample_rate, lengths)
        batch = audio.shape[0]
        layer_length = 8
        layers = tuple(torch.zeros(batch, layer_length, 1280) for _layer_id in layer_ids)
        return EncoderPrefix(
            targets=targets,
            layers=layers,
            layer_ids=tuple(int(layer_id) for layer_id in layer_ids),
            layer_lengths=torch.full((batch,), layer_length, dtype=torch.long),
        )


def _waveform_sample(*, sample_rate: int = 16_000, frames: int | None = None) -> dict[Any, Any]:
    length = frames if frames is not None else max(sample_rate // 4_000, 4)
    waveform = torch.zeros(1, length)
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta={},
        )
    }


def _bicodec_sample() -> dict[Any, Any]:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.BICODEC: {"semantic": torch.arange(8)}},
            meta={},
        )
    }


def test_emilia_pre_vq_produce_aligns_waveform_and_bicodec(monkeypatch, tmp_path) -> None:
    waveform = _Dataset([_waveform_sample(), _waveform_sample()])
    bicodec = _Dataset([_bicodec_sample(), _bicodec_sample()])
    source = _EmiliaStub(waveform, bicodec)
    resource = EmiliaPreVQTargets(source, root=tmp_path)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "scripts.emilia.pre_vq_targets.glm_source_revision",
        lambda _model: "b" * 40,
    )
    monkeypatch.setattr(
        "scripts.emilia.pre_vq_targets.materializer_identity",
        lambda *_: ("c" * 40, "d" * 64),
    )

    status = produce(
        resource,
        device="cpu",
        batch_size=2,
        shard_samples=2,
        verify_determinism=False,
        verify_forward_tokens=False,
        tokenizer_factory=cast(
            "Callable[..., GLM4PreVQTokenizer]",
            lambda *_args, **_kwargs: _Tokenizer(),
        ),
    )

    assert status.completed_samples == 2
    store = resource.open()
    assert len(store) == 2
    first = store.get("sample-0")
    assert first.target_features.shape == (2, 1280)
    assert first.target_ids.shape == (2,)
    layers = resource.open_layers()
    assert len(layers) == 2
    assert layers.layer_ids == (8, 16)
    layer0 = layers.get("sample-0")
    assert layer0.layer_length == 8
    assert set(layer0.layers) == {8, 16}
    assert layer0.layers[8].shape == (8, 1280)


def test_emilia_pre_vq_produce_resamples_native_24khz(monkeypatch, tmp_path) -> None:
    waveform = _Dataset(
        [
            _waveform_sample(sample_rate=24_000, frames=48),
            _waveform_sample(sample_rate=24_000, frames=48),
        ]
    )
    bicodec = _Dataset([_bicodec_sample(), _bicodec_sample()])
    source = _EmiliaStub(waveform, bicodec)
    resource = EmiliaPreVQTargets(source, root=tmp_path)  # type: ignore[arg-type]
    seen_rates: list[int] = []

    class _RecordingTokenizer(_Tokenizer):
        def extract_prefix(
            self,
            audio: Tensor,
            sample_rate: int,
            lengths: Tensor,
            *,
            layer_ids: Sequence[int],
            storage_device: torch.device | str | None = None,
            timing: MutableMapping[str, float] | None = None,
        ) -> EncoderPrefix:
            seen_rates.append(int(sample_rate))
            return super().extract_prefix(
                audio,
                sample_rate,
                lengths,
                layer_ids=layer_ids,
                storage_device=storage_device,
            )

    monkeypatch.setattr(
        "scripts.emilia.pre_vq_targets.glm_source_revision",
        lambda _model: "b" * 40,
    )
    monkeypatch.setattr(
        "scripts.emilia.pre_vq_targets.materializer_identity",
        lambda *_: ("c" * 40, "d" * 64),
    )

    status = produce(
        resource,
        device="cpu",
        batch_size=2,
        shard_samples=2,
        verify_determinism=False,
        verify_forward_tokens=False,
        tokenizer_factory=cast(
            "Callable[..., GLM4PreVQTokenizer]",
            lambda *_args, **_kwargs: _RecordingTokenizer(),
        ),
    )

    assert status.completed_samples == 2
    assert seen_rates == [16_000]


def test_emilia_pre_vq_upstream_status_uses_open_live(monkeypatch, tmp_path) -> None:
    waveform = _Dataset([_waveform_sample()])
    bicodec = _Dataset([_bicodec_sample(), _bicodec_sample()])
    source = _EmiliaStub(waveform, bicodec)
    resource = EmiliaPreVQTargets(source, root=tmp_path)  # type: ignore[arg-type]
    calls = {"status": 0, "open_live": 0}
    view = source.tokenize("bicodec")
    original_status = view.status
    original_open_live = view.open_live

    def status() -> SimpleNamespace:
        calls["status"] += 1
        return original_status()

    def open_live(*, timeout: float | None = None, poll_interval: float = 0.1) -> _Dataset:
        calls["open_live"] += 1
        return original_open_live(timeout=timeout, poll_interval=poll_interval)

    monkeypatch.setattr(view, "status", status)
    monkeypatch.setattr(view, "open_live", open_live)
    monkeypatch.setattr(source, "tokenize", lambda *_args, **_kwargs: view)

    upstream = resource.upstream_status()

    assert upstream.completed_samples == 2
    assert upstream.sealed is True
    assert calls == {"status": 0, "open_live": 1}


def test_emilia_resource_exposes_pre_vq_entry() -> None:
    resource = Emilia(language="en")

    targets = resource.pre_vq(root="/tmp/pre-vq")

    assert isinstance(targets, EmiliaPreVQTargets)
    assert targets.source is resource


@pytest.mark.parametrize("failure", ["before_layers", "after_layers", "before_pair_commit"])
def test_pair_restart_recovers_interrupted_append(monkeypatch, tmp_path, failure) -> None:
    import zhuyin.tokenizers.pre_vq_pair as pair_module
    from zhuyin.tokenizers.teacher_layer_store import TeacherLayerWriter

    source = _EmiliaStub(
        _Dataset([_waveform_sample(), _waveform_sample()]),
        _Dataset([_bicodec_sample(), _bicodec_sample()]),
    )
    resource = EmiliaPreVQTargets(source, root=tmp_path)  # type: ignore[arg-type]
    monkeypatch.setattr("scripts.emilia.pre_vq_targets.glm_source_revision", lambda _: "b" * 40)
    monkeypatch.setattr(
        "scripts.emilia.pre_vq_targets.materializer_identity", lambda *_: ("c" * 40, "d" * 64)
    )

    def run():
        return produce(
            resource,
            device="cpu",
            batch_size=1,
            shard_samples=1,
            verify_determinism=False,
            verify_forward_tokens=False,
            tokenizer_factory=cast(
                Callable[..., GLM4PreVQTokenizer], lambda *_a, **_k: _Tokenizer()
            ),
        )

    original = TeacherLayerWriter.append
    publish = pair_module.atomic_json

    def fail_append(writer, records):
        if failure == "after_layers":
            original(writer, records)
        raise OSError("injected interruption")

    def fail_publish(path, value):
        if value["completed_samples"] > 0:
            raise OSError("injected interruption")
        publish(path, value)

    with monkeypatch.context() as patch:
        if failure == "before_pair_commit":
            patch.setattr(pair_module, "atomic_json", fail_publish)
        else:
            patch.setattr(TeacherLayerWriter, "append", fail_append)
        with pytest.raises(OSError, match="injected"):
            run()
    # Readers see only the common commit, including when both indexes advanced.
    assert resource.status().completed_samples == 0
    assert len(resource.open()) == len(resource.open_layers()) == 0
    with pytest.warns(RuntimeWarning, match="Recovering"):
        status = run()
    assert status.completed_samples == 2
    assert len(resource.open()) == len(resource.open_layers()) == 2
    assert resource.open().get("sample-1").sample_id == "sample-1"
    # Normal restarts do not append duplicate samples.
    assert run().completed_samples == 2


def test_emilia_input_features_workflow_resumes(monkeypatch, tmp_path) -> None:
    from scripts.emilia import glm4_input_features as workflow
    from zhuyin.datasets.emilia_glm4_fe import EmiliaGLM4InputFeatures

    class Extractor:
        backend = SimpleNamespace(sample_rate=16000, feature_extractor=SimpleNamespace(n_mels=2))

        def extract_feature_mapping(self, audio, sample_rate, lengths):
            assert sample_rate == 16000
            return {
                "input_features": torch.ones(len(audio), 2, 4),
                "attention_mask": torch.ones(len(audio), 4, dtype=torch.long),
            }

    source = _EmiliaStub(
        _Dataset([_waveform_sample(), _waveform_sample()]),
        _Dataset([_bicodec_sample(), _bicodec_sample()]),
    )
    resource = EmiliaGLM4InputFeatures(source, root=tmp_path)  # type: ignore[arg-type]
    monkeypatch.setattr(workflow, "materializer_identity", lambda *_: ("a" * 40, "b" * 64))
    factory = cast(Callable[..., GLM4PreVQTokenizer], lambda *_a, **_k: Extractor())
    first = workflow.produce(resource, max_new_samples=1, tokenizer_factory=factory)
    assert first.completed_samples == 1
    second = workflow.produce(resource, tokenizer_factory=factory)
    assert second.completed_samples == 2
    assert resource.open().get("sample-1").input_features.shape == (2, 4)


def test_feature_resources_construct_with_default_roots() -> None:
    from zhuyin.datasets.unist import UniST

    emilia = Emilia()
    waveform = UniST().decode_bicodec()
    resources = (
        emilia.pre_vq(),
        emilia.glm4_input_features(),
        waveform.pre_vq(),
        waveform.glm4_input_features(),
    )
    for resource in resources:
        assert resource.root is None
        assert resource.output_dir.is_absolute()
