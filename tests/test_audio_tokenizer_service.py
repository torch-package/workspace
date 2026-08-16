from __future__ import annotations

from types import SimpleNamespace

import pytest
from anydataset.types import AudioView

from scripts import _audio_tokenizers as tokenizers


def test_audio_tokenizer_service_allows_slow_provider_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    servers: list[dict[str, object]] = []

    class _Server:
        def __init__(self, **options: object) -> None:
            servers.append(options)

        def __enter__(self) -> _Server:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(tokenizers, "resolve_devices", lambda _device: ("cuda:0",))
    monkeypatch.setattr(
        tokenizers,
        "audio_tokenizer_binding",
        lambda _name: SimpleNamespace(output=AudioView.LONGCAT),
    )
    monkeypatch.setattr(tokenizers, "audio_tokenizer_factory", lambda _name: lambda _device: None)
    monkeypatch.setattr(tokenizers, "ProviderServer", _Server)

    with tokenizers.audio_tokenizer_service("longcat", "cuda:0") as service:
        assert service.devices == ("cuda:0",)

    assert len(servers) == 1
    assert servers[0]["startup_timeout"] == 300.0
