"""Workspace GLM factory composition; numerical contracts live in AnyTrain."""

from __future__ import annotations

from types import SimpleNamespace

from anytrain.audio.codec.glm4 import features

from zhuyin.tokenizers import glm4_pre_vq


def test_workspace_preserves_upstream_feature_contracts() -> None:
    assert glm4_pre_vq.GLM4PreVQTokenizer is features.GLM4PreVQTokenizer
    assert glm4_pre_vq.EncoderPrefix is features.EncoderPrefix
    assert glm4_pre_vq.PaddedPreVQTargets is features.PaddedPreVQTargets


def test_factory_uses_workspace_pinned_backend(monkeypatch) -> None:
    backend = object()
    calls = []

    def factory(name):
        assert name == "glm4"

        def load(device):
            calls.append(device)
            return SimpleNamespace(tokenizer=SimpleNamespace(backend=backend))

        return load

    def adapter(value, *, verify_forward_tokens):
        return SimpleNamespace(backend=value, verify_forward_tokens=verify_forward_tokens)

    monkeypatch.setattr("zhuyin._model_factories.audio_tokenizer_factory", factory)
    monkeypatch.setattr(glm4_pre_vq, "GLM4PreVQTokenizer", adapter)
    result = glm4_pre_vq.glm4_pre_vq_tokenizer("cpu", verify_forward_tokens=False)
    assert result.backend is backend
    assert result.verify_forward_tokens is False
    assert calls == ["cpu"]
