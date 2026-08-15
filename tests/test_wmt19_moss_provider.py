from __future__ import annotations

import builtins
import pickle
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin.datasets.wmt19._moss import (
    DEFAULT_CODEC_MODEL,
    DEFAULT_CODEC_REVISION,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    MossProviderFactory,
    PairedMossProvider,
    text_schema,
    token_schema,
    waveform_schema,
)
from zhuyin.models import MOSS_TTS


def test_paired_moss_provider_generates_two_waveforms_with_source_reference() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = Role.TARGET
            self.calls: list[tuple[str, Role | None, int | None]] = []

        def synthesize_batch(
            self,
            batch: Any,
            *,
            reference_role: Role | None,
        ) -> list[AudioItem]:
            role = Role.SOURCE if reference_role is None else Role.TARGET
            item = cast(TextItem, batch.sample[role, Modality.TEXT])
            texts = cast(list[str], item.views[TextView.TEXT])
            text = texts[0]
            reference_samples = None
            if reference_role is not None:
                audio = cast(AudioItem, batch.sample[Role.SOURCE, Modality.AUDIO])
                waveforms, _sample_rates = audio.views[AudioView.WAVEFORM]
                reference_samples = int(waveforms.shape[-1])
            self.calls.append((text, reference_role, reference_samples))
            waveform = (
                torch.arange(20).reshape(1, 20) if text == "source" else torch.full((1, 4), 9)
            )
            return [
                AudioItem(
                    views={AudioView.WAVEFORM: (waveform, 10)},
                    meta={AudioMeta.DURATION: waveform.shape[-1] / 10},
                )
            ]

    underlying = FakeProvider()
    provider = PairedMossProvider(cast(Any, underlying), reference_seconds=0.5)

    output = provider(_sample("source", "target"))

    assert provider.output is AudioView.WAVEFORM
    assert set(output) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.TARGET, Modality.AUDIO),
    }
    source = cast(AudioItem, output[Role.SOURCE, Modality.AUDIO])
    target = cast(AudioItem, output[Role.TARGET, Modality.AUDIO])
    assert torch.equal(
        source.views[AudioView.WAVEFORM][0],
        torch.arange(20).reshape(1, 20),
    )
    assert torch.equal(
        target.views[AudioView.WAVEFORM][0],
        torch.full((1, 4), 9),
    )
    assert underlying.calls == [
        ("source", None, None),
        ("target", Role.SOURCE, 5),
    ]
    assert underlying.reference_role is Role.TARGET


def test_paired_moss_batch_keeps_references_pair_local() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None
            self.calls: list[tuple[list[str], Role | None, list[int] | None]] = []

        def synthesize_batch(
            self,
            batch: Any,
            *,
            reference_role: Role | None,
        ) -> list[AudioItem]:
            role = Role.SOURCE if reference_role is None else Role.TARGET
            item = cast(TextItem, batch.sample[role, Modality.TEXT])
            texts = cast(list[str], item.views[TextView.TEXT])
            references: list[int] | None = None
            if reference_role is None:
                markers = [int(text.removeprefix("source-")) for text in texts]
            else:
                audio = cast(AudioItem, batch.sample[Role.SOURCE, Modality.AUDIO])
                waveforms, _sample_rates = audio.views[AudioView.WAVEFORM]
                markers = [int(value) for value in waveforms[:, 0, 0].tolist()]
                references = markers
            self.calls.append((texts, reference_role, references))
            return [
                AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.full((1, 4), marker + (10 if references else 0)),
                            10,
                        )
                    },
                    meta={AudioMeta.DURATION: 0.4},
                )
                for marker in markers
            ]

    underlying = FakeProvider()
    provider = PairedMossProvider(cast(Any, underlying))

    outputs = provider.call_batch(
        (
            _sample("source-1", "target-1"),
            _sample("source-2", "target-2"),
        )
    )

    assert underlying.calls == [
        (["source-1", "source-2"], None, None),
        (["target-1", "target-2"], Role.SOURCE, [1, 2]),
    ]
    assert underlying.reference_role is None
    target_markers = [
        int(
            cast(AudioItem, output[Role.TARGET, Modality.AUDIO])
            .views[AudioView.WAVEFORM][0][0, 0]
            .item()
        )
        for output in outputs
    ]
    assert target_markers == [11, 12]


def test_paired_moss_provider_uses_translation_branch_roles() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.reference_role: Role | None = None
            self.calls: list[tuple[str, Role | None, int | None]] = []

        def synthesize_batch(
            self,
            batch: Any,
            *,
            reference_role: Role | None,
        ) -> list[AudioItem]:
            role = Role.TARGET if reference_role is None else Role.SOURCE
            item = cast(TextItem, batch.sample[role, Modality.TEXT])
            texts = cast(list[str], item.views[TextView.TEXT])
            text = texts[0]
            marker = None
            if reference_role is not None:
                audio = cast(AudioItem, batch.sample[reference_role, Modality.AUDIO])
                waveforms, _sample_rates = audio.views[AudioView.WAVEFORM]
                marker = int(waveforms[0, 0, 0].item())
            self.calls.append((text, reference_role, marker))
            value = 7 if reference_role is None else 9
            waveform = torch.full((1, 4), value)
            return [
                AudioItem(
                    views={AudioView.WAVEFORM: (waveform, 10)},
                    meta={AudioMeta.DURATION: 0.4},
                )
            ]

    underlying = FakeProvider()
    provider = PairedMossProvider(
        cast(Any, underlying),
        source_role=Role.TARGET,
        target_role=Role.SOURCE,
    )
    sample = {
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: "english source"},
            meta={TextMeta.LANG: Lang.EN},
        ),
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: "chinese target"},
            meta={TextMeta.LANG: Lang.ZH},
        ),
    }

    output = provider(sample)

    assert set(output) == {
        (Role.TARGET, Modality.AUDIO),
        (Role.SOURCE, Modality.AUDIO),
    }
    assert underlying.calls == [
        ("english source", None, None),
        ("chinese target", Role.TARGET, 7),
    ]


def test_moss_provider_factory_identity_is_global_and_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "anytrain" or name.startswith("anytrain."):
            pytest.fail("factory construction and provider_id must not import AnyTrain")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    first = MossProviderFactory(
        reference_seconds=8.0,
        model_path="/machine-a/models/moss",
        codec_model_path="/machine-a/models/codec",
        cache_dir="/machine-a/cache",
        local_files_only=True,
    )
    second = MossProviderFactory(
        reference_seconds=8.0,
        model_path="/machine-b/models/moss",
        codec_model_path="/machine-b/models/codec",
        cache_dir="/machine-b/cache",
        local_files_only=False,
    )

    assert first.provider_id == second.provider_id
    assert first.provider_id.startswith("paired-moss-tts-v1:")
    assert "wmt19" not in first.provider_id
    assert "filter" not in first.provider_id
    assert "machine-a" not in first.provider_id
    assert MossProviderFactory(reference_seconds=4.0).provider_id != first.provider_id
    assert MossProviderFactory(reference_seconds=8).provider_id == first.provider_id
    assert (
        MossProviderFactory(source_role=Role.TARGET, target_role=Role.SOURCE).provider_id
        != MossProviderFactory().provider_id
    )
    assert (
        MossProviderFactory(model="another/moss").provider_id != MossProviderFactory().provider_id
    )
    assert (
        MossProviderFactory(revision="another-revision").provider_id
        != MossProviderFactory().provider_id
    )
    assert (
        MossProviderFactory(codec_revision="another-revision").provider_id
        != MossProviderFactory().provider_id
    )
    assert MossProviderFactory(dtype="float16").provider_id != MossProviderFactory().provider_id
    assert (
        MossProviderFactory(attn_implementation="eager").provider_id
        != MossProviderFactory().provider_id
    )
    with pytest.raises(FrozenInstanceError):
        first.reference_seconds = None  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(first)) == first


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_moss_factory_rejects_non_finite_positive_floats(value: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        MossProviderFactory(reference_seconds=value)
    with pytest.raises(ValueError, match="finite and positive"):
        MossProviderFactory(temperature=value)


def test_moss_provider_factory_loads_backend_only_when_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anydataset.provider as provider_module

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeMossTTSProvider:
        def __init__(self, model: str, **kwargs: Any) -> None:
            self.reference_role = kwargs["reference_role"]
            calls.append((model, kwargs))

        def synthesize_batch(
            self,
            _batch: Any,
            *,
            reference_role: Role | None,
        ) -> list[AudioItem]:
            del reference_role
            raise AssertionError("factory test must not synthesize")

    monkeypatch.setattr(
        provider_module,
        "MossTTSProvider",
        FakeMossTTSProvider,
    )
    monkeypatch.setattr(
        MossProviderFactory,
        "_model_source",
        lambda self: str(Path(self.model_path or tmp_path / "moss")),
    )
    monkeypatch.setattr(
        MossProviderFactory,
        "_codec_source",
        lambda self: str(Path(self.codec_model_path or tmp_path / "codec")),
    )
    factory = MossProviderFactory(
        model_path=tmp_path / "moss",
        codec_model_path=tmp_path / "codec",
        cache_dir=tmp_path / "cache",
        reference_seconds=3.0,
        sample_rate=24_000,
        max_new_tokens=128,
        do_sample=False,
    )

    provider = factory("cuda:3")

    assert isinstance(provider, PairedMossProvider)
    assert provider.reference_seconds == 3.0
    assert calls[0][0] == str(tmp_path / "moss")
    kwargs = calls[0][1]
    assert kwargs["codec_model"] == str(tmp_path / "codec")
    assert kwargs["cache_dir"] == str(tmp_path / "cache")
    assert kwargs["device"] == "cuda:3"
    assert kwargs["revision"] is None
    assert kwargs["dtype"] == "auto"
    assert kwargs["attn_implementation"] == "sdpa"
    assert kwargs["reference_role"] is None
    assert kwargs["runtime_kwargs"] == {"do_sample": False}
    assert kwargs["options"].sample_rate == 24_000
    assert kwargs["options"].max_new_tokens == 128


def test_moss_provider_factory_resolves_remote_artifacts_to_pinned_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anydataset.provider as provider_module
    calls: list[dict[str, Any]] = []
    model_snapshot = tmp_path / "model-snapshot"
    codec_snapshot = tmp_path / "codec-snapshot"

    class FakeMossTTSProvider:
        def __init__(self, _model: str, **kwargs: Any) -> None:
            self.reference_role = kwargs["reference_role"]
            calls.append(kwargs)

        def synthesize_batch(
            self,
            _batch: Any,
            *,
            reference_role: Role | None,
        ) -> list[AudioItem]:
            del reference_role
            raise AssertionError("factory test must not synthesize")

    monkeypatch.setattr(provider_module, "MossTTSProvider", FakeMossTTSProvider)
    def ensure(artifact: Any, **kwargs: Any) -> Path:
        calls.append({"repo_id": artifact.repo, **kwargs})
        return model_snapshot if artifact.repo == DEFAULT_MODEL else codec_snapshot

    monkeypatch.setattr(type(MOSS_TTS), "ensure", ensure)
    factory = MossProviderFactory(
        cache_dir=tmp_path / "cache",
        local_files_only=True,
    )

    factory("cpu")

    assert calls[0] == {
        "repo_id": DEFAULT_MODEL,
        "cache_dir": tmp_path / "cache",
        "local_files_only": True,
        "path": None,
    }
    assert calls[1] == {
        "repo_id": DEFAULT_CODEC_MODEL,
        "cache_dir": tmp_path / "cache",
        "local_files_only": True,
        "path": None,
    }
    assert calls[2]["codec_model"] == str(codec_snapshot)
    assert calls[2]["revision"] is None


def test_moss_schema_helpers_cover_both_roles() -> None:
    texts = text_schema()
    text_refs = {
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert set(texts) == text_refs
    for requirement in texts.values():
        assert isinstance(requirement, TextReq)
        assert requirement.views == frozenset({TextView.TEXT})
        assert requirement.meta == frozenset({TextMeta.LANG})

    waveforms = waveform_schema()
    assert set(waveforms) == text_refs | {
        (Role.SOURCE, Modality.AUDIO),
        (Role.TARGET, Modality.AUDIO),
    }
    for role in (Role.SOURCE, Role.TARGET):
        requirement = waveforms[role, Modality.AUDIO]
        assert isinstance(requirement, AudioReq)
        assert requirement.views == frozenset({AudioView.WAVEFORM})
        assert requirement.meta == frozenset({AudioMeta.DURATION})

    tokens = token_schema(AudioView.LONGCAT)
    for role in (Role.SOURCE, Role.TARGET):
        requirement = tokens[role, Modality.AUDIO]
        assert isinstance(requirement, AudioReq)
        assert requirement.views == frozenset({AudioView.LONGCAT})
        assert requirement.meta == frozenset({AudioMeta.DURATION})


def test_moss_factory_defaults_follow_anytrain_artifacts() -> None:
    factory = MossProviderFactory()

    assert factory.model == DEFAULT_MODEL
    assert factory.codec_model == DEFAULT_CODEC_MODEL
    assert factory.revision == DEFAULT_MODEL_REVISION
    assert factory.codec_revision == DEFAULT_CODEC_REVISION
    assert factory.reference_seconds is None


def _sample(source: str, target: str) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }
