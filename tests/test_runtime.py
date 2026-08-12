from __future__ import annotations

import pickle
from collections.abc import Callable

import pytest

from zhuyin import _runtime, env

Implementation = Callable[[], str]


def _implementation(name: str) -> Implementation:
    return lambda: name


def test_resolve_uses_explicit_device_location_base_priority() -> None:
    base = _runtime.Entry("speech", "waveform", _implementation("base"))
    location = _runtime.Entry("speech", "waveform", _implementation("location"))
    family = _runtime.Entry("speech", "waveform", _implementation("family"))
    exact = _runtime.Entry("speech", "waveform", _implementation("exact"))
    explicit = _runtime.Entry("speech", "waveform", _implementation("explicit"))
    overrides = _runtime.Overrides(
        location={env.Location.FUDAN: {"speech": location}},
        device={
            "cuda": {"speech": family},
            "cuda:1": {"speech": exact},
        },
    )

    resolved = _runtime.resolve(
        base,
        "cuda:1",
        overrides=overrides,
        location=env.Location.FUDAN,
    )
    bound = _runtime.resolve(
        base,
        ("cuda:0", "cpu"),
        explicit=explicit,
        overrides=overrides,
        location=env.Location.FUDAN,
    )

    assert tuple(item() for item in resolved.implementations) == ("exact",)
    assert tuple(item() for item in bound.implementations) == (
        "explicit",
        "explicit",
    )

    assert _runtime.resolve(
        base,
        "cuda:0",
        overrides=overrides,
        location=env.Location.FUDAN,
    ).implementations == (family.base,)
    assert _runtime.resolve(
        base,
        "cpu",
        overrides=overrides,
        location=env.Location.FUDAN,
    ).implementations == (location.base,)


def test_resolve_rejects_heterogeneous_multi_device_implementations() -> None:
    entry = _runtime.Entry("speech", "waveform", _implementation("base"))
    overrides = _runtime.Overrides(
        device={
            "cuda:0": {
                "speech": _runtime.Entry(
                    "speech", "waveform", _implementation("zero")
                )
            },
            "cuda:1": {
                "speech": _runtime.Entry(
                    "speech", "waveform", _implementation("one")
                )
            },
        }
    )

    with pytest.raises(ValueError, match="different implementations"):
        _runtime.resolve(
            entry,
            ("cuda:0", "cuda:1"),
            overrides=overrides,
            location=env.Location.FUDAN,
        )


def test_resolve_keeps_overrides_isolated_by_entry() -> None:
    speech = _runtime.Entry("speech", "waveform", "speech-base")
    tokenizer = _runtime.Entry("tokenizer", "tokens", "tokenizer-base")
    overrides = _runtime.Overrides(
        device={
            "cuda": {
                "speech": _runtime.Entry("speech", "waveform", "speech-cuda")
            }
        }
    )

    assert _runtime.resolve(
        speech,
        "cuda:0",
        overrides=overrides,
        location=env.Location.US,
    ).implementations == ("speech-cuda",)
    assert _runtime.resolve(
        tokenizer,
        "cuda:0",
        overrides=overrides,
        location=env.Location.US,
    ).implementations == ("tokenizer-base",)


def test_resolve_rejects_selected_capability_mismatch() -> None:
    entry = _runtime.Entry("speech", "waveform", "base")
    overrides = _runtime.Overrides(
        device={
            "cuda": {
                "speech": _runtime.Entry("speech", "tokens", "incompatible")
            }
        }
    )

    with pytest.raises(ValueError, match="declares capability 'tokens'"):
        _runtime.resolve(
            entry,
            "cuda:0",
            overrides=overrides,
            location=env.Location.FUDAN,
        )


def test_overrides_copy_and_freeze_nested_mappings() -> None:
    binding = _runtime.Entry("speech", "waveform", "cuda")
    entries = {"speech": binding}
    devices = {"cuda": entries}
    overrides = _runtime.Overrides(device=devices)

    entries["speech"] = _runtime.Entry("speech", "waveform", "changed")
    devices["cpu"] = {"speech": binding}

    assert overrides.device["cuda"]["speech"] is binding
    assert "cpu" not in overrides.device
    with pytest.raises(TypeError):
        overrides.device["cpu"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        overrides.device["cuda"]["speech"] = binding  # type: ignore[index]


def test_resolved_value_is_frozen_and_pickleable() -> None:
    resolved = _runtime.resolve(
        _runtime.Entry("speech", "waveform", "base"),
        ("cuda:0", "cuda:1"),
        location=env.Location.HZ,
    )

    assert pickle.loads(pickle.dumps(resolved)) == resolved
    with pytest.raises(AttributeError):
        resolved.location = env.Location.US  # type: ignore[misc]


def test_resolve_calls_anydataset_auto_resolution_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        calls.append(devices)
        return ("cuda:0", "cuda:1")

    monkeypatch.setattr(_runtime.anydataset_runtime, "resolve_devices", resolve_devices)

    resolved = _runtime.resolve(
        _runtime.Entry("speech", "waveform", "base"),
        "auto",
        location=env.Location.FUDAN,
    )

    assert calls == ["auto"]
    assert resolved.devices == ("cuda:0", "cuda:1")
    assert resolved.implementations == ("base", "base")


def test_resolve_reads_and_freezes_default_location_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locations = iter((env.Location.US, env.Location.FUDAN))
    calls = 0

    def location() -> env.Location:
        nonlocal calls
        calls += 1
        return next(locations)

    monkeypatch.setattr(_runtime.env, "location", location)
    overrides = _runtime.Overrides(
        location={
            env.Location.US: {
                "speech": _runtime.Entry("speech", "waveform", "us")
            },
            env.Location.FUDAN: {
                "speech": _runtime.Entry("speech", "waveform", "fudan")
            },
        }
    )

    resolved = _runtime.resolve(
        _runtime.Entry("speech", "waveform", "base"),
        ("cpu", "cpu"),
        overrides=overrides,
    )

    assert calls == 1
    assert resolved.location is env.Location.US
    assert resolved.implementations == ("us", "us")


def test_overrides_reject_mapping_key_that_targets_another_entry() -> None:
    with pytest.raises(ValueError, match="does not match entry key"):
        _runtime.Overrides(
            device={
                "cuda": {
                    "speech": _runtime.Entry("tokenizer", "tokens", "wrong")
                }
            }
        )
