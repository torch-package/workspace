from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import pytest

from zhuyin import _locations, env


@pytest.fixture(autouse=True)
def _clear_registry_caches() -> Iterator[None]:
    """Drop cached YAML so a test that patches the loader sees its own document."""

    def clear() -> None:
        for loader in (
            _locations._load,
            _locations._document,
            _locations._asset_declarations,
            _locations._location_assets,
        ):
            # A test may have replaced the loader with a plain function; the next
            # test's setup clears whatever the restored loader cached.
            drop = getattr(loader, "cache_clear", None)
            if drop is not None:
                drop()

    clear()
    yield
    clear()


def _session(location: str) -> AbstractContextManager[None]:
    """Enter one location with its homes pinned, avoiding unset-home warnings."""

    profile = _locations.profile(location)
    return env.context(
        LOCATION=location,
        STATIC_HOME=profile["static_home"],
        DYNAMIC_HOME=profile["dynamic_home"],
    )


def _asset_names() -> tuple[str, ...]:
    return tuple(_locations._asset_declarations())


def test_every_declared_asset_binds_below_a_declared_home() -> None:
    profiles = _locations.implemented_profiles()
    declarations = _locations._asset_declarations()

    assert profiles
    assert _asset_names()
    for location, profile in profiles.items():
        with _session(location):
            for name in _asset_names():
                locations = declarations[name].get("locations")
                if locations is not None and location not in locations:
                    # A location-restricted asset refuses to guess elsewhere.
                    with pytest.raises(LookupError, match="only declared for locations"):
                        env.asset_root(name)
                    continue
                resolved = _locations.asset(name, location)
                relative = Path(resolved["relative"]).expanduser()
                root = env.asset_root(name)
                if relative.is_absolute():
                    # A declared absolute path deliberately bypasses both homes.
                    assert root == relative, f"{name} must resolve to its absolute declaration"
                    continue
                assert any(
                    root == profile[home] or profile[home] in root.parents
                    for home in ("static_home", "dynamic_home")
                ), f"{name} resolved outside both homes for {location}: {root}"


def test_asset_root_uses_an_exported_home_before_the_location_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/custom/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/custom/dynamic")

    assert env.asset_root("common_voice/source") == Path("/custom/static/datasets/common_voice")
    assert env.asset_root("common_voice/tokenized/staging") == Path(
        "/custom/dynamic/anydataset/materialize/common_voice_tokenized"
    )


def test_explicit_root_wins_over_every_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/custom/static")

    assert env.asset_root("common_voice/source", root=tmp_path) == tmp_path


def test_unknown_asset_name_raises_instead_of_guessing() -> None:
    with pytest.raises(KeyError, match="unknown workspace asset"):
        env.asset_root("common_voice/does-not-exist")


def test_location_override_replaces_only_declared_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _locations,
        "_location_assets",
        lambda location: {"audio_bpe": {"relative": "bpe-flat", "format": "flat"}},
    )

    with _session("fudan"):
        assert env.asset_root("audio_bpe") == Path("/mnt/pami202/zhuyin/bpe-flat")
        assert env.asset_format("audio_bpe") == "flat"
        # The untouched parent still comes from the shared declaration.
        assert _locations.asset("audio_bpe", "fudan")["parent"] == "static"


def test_absolute_relative_bypasses_both_homes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _locations,
        "_location_assets",
        lambda location: {"audio_bpe": {"relative": "/opt/workspace-bpe"}},
    )

    with _session("fudan"):
        assert env.asset_root("audio_bpe") == Path("/opt/workspace-bpe")


def test_assets_document_rejects_unknown_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {"assets": {"audio_bpe": {"parent": "static", "relative": "bpe", "x": 1}}}
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="unknown fields"):
        _locations._asset_declarations()


def test_assets_document_requires_parent_and_relative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {"assets.yaml": {"assets": {"audio_bpe": {"format": "flat"}}}}
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="must declare parent and relative"):
        _locations._asset_declarations()


def test_location_override_cannot_invent_an_asset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _locations,
        "_load",
        lambda filename: (
            {"location": "fudan", "assets": {"not-an-asset": {"relative": "x"}}}
            if filename == "fudan.yaml"
            else {"assets": {"audio_bpe": {"parent": "static", "relative": "bpe"}}}
        ),
    )

    with pytest.raises(ValueError, match="not a declared asset"):
        _locations._location_assets("fudan")


def test_location_scoped_asset_resolves_only_where_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {
            "assets": {"x/only": {"locations": ["fudan"], "parent": "static", "relative": "x"}}
        },
        "fudan.yaml": {"location": "fudan", "static": "/static", "dynamic": "/dynamic"},
        "hz.yaml": {"location": "hz", "static": "/static", "dynamic": "/dynamic"},
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with _session("fudan"):
        assert env.asset_root("x/only") == Path("/static/x")

    with _session("hz"), pytest.raises(LookupError, match="only declared for locations"):
        env.asset_root("x/only")


def test_location_scoped_asset_needs_its_location_to_declare_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {"assets": {"x/only": {"locations": ["fudan"]}}},
        "fudan.yaml": {"location": "fudan", "static": "/static", "dynamic": "/dynamic"},
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="has no parent, relative"):
        _locations.asset("x/only", "fudan")


def test_asset_locations_must_name_known_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {"assets": {"x/only": {"locations": ["mars"]}}},
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="locations entries must be one of"):
        _locations._asset_declarations()


def test_location_override_cannot_restrict_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {"assets": {"audio_bpe": {"parent": "static", "relative": "bpe"}}},
        "fudan.yaml": {
            "location": "fudan",
            "static": "/static",
            "dynamic": "/dynamic",
            "assets": {"audio_bpe": {"locations": ["hz"]}},
        },
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="must not restrict locations"):
        _locations._location_assets("fudan")


def test_asset_entrance_and_parameters_are_declared() -> None:
    with _session("fudan"):
        assert env.asset_entrance("emilia/tokenized") == "zhuyin.datasets.emilia.Emilia.tokenize"
        assert env.asset_parameters("emilia/tokenized") == {
            "tokenizer": None,
            "language": None,
            "subset": None,
            "split": None,
        }
        # A pinned parameter carries its fixed value.
        assert env.asset_entrance("emilia/pre_vq") == "zhuyin.datasets.emilia.Emilia.pre_vq"
        assert env.asset_parameters("emilia/pre_vq") == {"feature_dtype": "float32"}
        # Plain physical roots declare no data entrance.
        assert env.asset_entrance("debug") is None
        assert env.asset_parameters("debug") is None


def test_declared_entrances_are_dotted_and_parameter_names_are_identifiers() -> None:
    with _session("local"):
        for name in _asset_names():
            entrance = env.asset_entrance(name)
            parameters = env.asset_parameters(name)
            if entrance is None:
                assert parameters is None
                continue
            assert entrance.count(".") >= 1
            assert parameters, name
            for parameter in parameters:
                assert parameter.isidentifier(), (name, parameter)


def test_location_may_override_declared_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _locations,
        "_location_assets",
        lambda location: {"emilia/tokenized": {"parameters": {"tokenizer": "longcat"}}},
    )

    with _session("fudan"):
        assert env.asset_parameters("emilia/tokenized") == {"tokenizer": "longcat"}
        assert env.asset_entrance("emilia/tokenized") == "zhuyin.datasets.emilia.Emilia.tokenize"


def test_location_override_cannot_change_the_entrance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents: dict[str, Any] = {
        "assets.yaml": {"assets": {"emilia/tokenized": {"parent": "static", "relative": "x"}}},
        "fudan.yaml": {
            "location": "fudan",
            "static": "/static",
            "dynamic": "/dynamic",
            "assets": {"emilia/tokenized": {"entrance": "zhuyin.datasets.other.Thing"}},
        },
    }
    monkeypatch.setattr(_locations, "_load", lambda filename: documents[filename])

    with pytest.raises(ValueError, match="logical entrance"):
        _locations._location_assets("fudan")


def test_asset_declaration_rejects_bad_entrance_or_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def documents(entry: dict[str, Any]) -> dict[str, Any]:
        return {"assets.yaml": {"assets": {"audio_bpe": entry}}}

    cases = (
        ({"parent": "static", "relative": "bpe", "entrance": "not-dotted"}, "dotted"),
        ({"parent": "static", "relative": "bpe", "parameters": ["x"]}, "entrance together"),
        (
            {"parent": "static", "relative": "bpe", "entrance": "a.b", "parameters": ["1bad"]},
            "parameter names",
        ),
        (
            {
                "parent": "static",
                "relative": "bpe",
                "entrance": "a.b",
                "parameters": {"x": ["nested"]},
            },
            "must be a scalar or null",
        ),
        (
            {"parent": "static", "relative": "bpe", "entrance": "a.b", "parameters": []},
            "at least one parameter",
        ),
    )

    def loader(payload: dict[str, Any]) -> Any:
        def load(filename: str) -> Any:
            return payload[filename]

        return load

    for entry, message in cases:
        monkeypatch.setattr(_locations, "_load", loader(documents(entry)))
        with pytest.raises((ValueError, TypeError), match=message):
            _locations._asset_declarations()
