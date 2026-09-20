from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)
from torch import Tensor, nn

from scripts.unist import pre_vq_targets as module
from scripts.unist.pre_vq_targets import produce
from zhuyin.datasets.unist_pre_vq import UniSTPreVQTargets
from zhuyin.tokenizers.glm4_pre_vq import DeterminismReport, PaddedPreVQTargets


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

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[Any, Any]:
        return self.samples[index]

    @staticmethod
    def sample_id(index: int) -> str:
        return f"sample-{index}"

    def close(self) -> None:
        pass


class _Source:
    split = "test"
    revision = "a" * 40

    def __init__(self, dataset: _Dataset) -> None:
        self.dataset = dataset

    def load(self) -> _Dataset:
        return self.dataset


class _Waveform:
    input_id = "waveform-input"

    def __init__(self, source: _Source, dataset: _Dataset) -> None:
        self.source = source
        self.dataset = dataset

    def load(self) -> _Dataset:
        return self.dataset

    def status(self) -> Any:
        return SimpleNamespace(completed_samples=len(self.dataset), sealed=True)


class _Tokenizer:
    feature_dim = 1280
    verify_forward_tokens = True

    def __init__(self) -> None:
        self.codebook = torch.stack(
            (torch.zeros(1280), torch.ones(1280)),
            dim=0,
        )
        self.backend = SimpleNamespace(
            model=_GateModel(),
        )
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
            features,
            ids,
            torch.full((batch,), 2, dtype=torch.long),
        )


def _source_sample(index: int) -> dict[Any, Any]:
    semantic_length = 5 + index
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.arange(semantic_length).reshape(-1, 1),
                    "global": torch.arange(32).reshape(-1, 1),
                },
                AudioView.GLM4: torch.tensor([[index], [index + 1]]),
            }
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"reference-{index}"},
            meta={},
        ),
    }


def _waveform_sample(index: int) -> dict[Any, Any]:
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.ones((1, 16 + index)), 16_000)}
        )
    }


def test_unist_pre_vq_materializer_smoke_and_oracle_adapter(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    source_dataset = _Dataset([_source_sample(0), _source_sample(1)])
    waveform_dataset = _Dataset([_waveform_sample(0), _waveform_sample(1)])
    resource = UniSTPreVQTargets(
        _Waveform(_Source(source_dataset), waveform_dataset),  # type: ignore[arg-type]
        root=tmp_path,
    )
    tokenizer = _Tokenizer()
    monkeypatch.setattr(module, "glm_source_revision", lambda _model: "b" * 40)
    monkeypatch.setattr(module, "materializer_identity", lambda *_: ("c" * 40, "d" * 64))

    status = produce(
        resource,
        device="cpu",
        batch_size=2,
        shard_samples=2,
        tokenizer_factory=lambda *_args, **_kwargs: tokenizer,  # type: ignore[arg-type]
    )

    assert status.to_dict()["completed_samples"] == 2
    assert status.sealed
    assert len(tuple((tmp_path / "shards").glob("*.pt"))) == 1
    assert resource.open().records()[0].semantic_length == 5
    oracle = tuple(resource.oracle_inputs())
    assert [record.sample_id for record in oracle] == ["sample-0", "sample-1"]
    assert oracle[0].reconstructed_ids.tolist() == [0, 0]
    assert oracle[0].original_ids.tolist() == [0, 1]
    assert oracle[0].global_ids.shape == (32,)
    assert oracle[0].reference_text == "reference-0"


def test_unist_input_features_workflow_resumes(tmp_path, monkeypatch) -> None:
    from scripts.unist import glm4_input_features as workflow
    from zhuyin.datasets.unist_glm4_fe import UniSTGLM4InputFeatures

    class Extractor:
        backend = SimpleNamespace(sample_rate=16000, feature_extractor=SimpleNamespace(n_mels=2))

        def extract_feature_mapping(self, audio, sample_rate, lengths):
            assert sample_rate == 16000
            return {
                "input_features": torch.ones(len(audio), 2, 4),
                "attention_mask": torch.ones(len(audio), 4, dtype=torch.long),
            }

    source = _Source(_Dataset([_source_sample(0), _source_sample(1)]))
    waveform = _Waveform(source, _Dataset([_waveform_sample(0), _waveform_sample(1)]))
    resource = UniSTGLM4InputFeatures(waveform, root=tmp_path)  # type: ignore[arg-type]
    monkeypatch.setattr(workflow, "materializer_identity", lambda *_: ("a" * 40, "b" * 64))

    def factory(*_a, **_k) -> Any:
        return Extractor()

    assert (
        workflow.produce(resource, max_new_samples=1, tokenizer_factory=factory).completed_samples
        == 1
    )
    assert workflow.produce(resource, tokenizer_factory=factory).completed_samples == 2
    assert resource.open().get("sample-1").input_features.shape == (2, 4)
