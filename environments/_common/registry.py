#!/usr/bin/env python3
"""Read and validate the workspace runtime/profile registry.

Profiles describe workflow capabilities and support status. Runtimes describe
one installable dependency closure. Multiple profiles may therefore point to
the same runtime while retaining separate workload names and probe gates.

``default.yaml`` is the shared registry. ``_locations/<location>.yaml`` may
override it per location: same-id entries merge field-by-field, and list-valued
fields replace the default list instead of concatenating. ``LOCATION`` selects
the overlay; it defaults to ``fudan``. Every public loader accepts an explicit
keyword-only ``location`` so callers can compare locations without rewriting the
environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError as exc:  # isolated runtimes bootstrap PyYAML via install.sh
    raise RuntimeError(
        "the environment registry requires PyYAML; install it with "
        '"$target_python" -m pip install "pyyaml>=6"'
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "default.yaml"
LOCATIONS = ROOT / "_locations"
DEFAULT_LOCATION = "fudan"
STATUSES = frozenset({"production", "probe", "legacy"})
SCOPES = frozenset({"producer", "training", "sidecar"})
KINDS = frozenset({"workspace", "sidecar"})
GIT_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+ @ git\+https://.+@[0-9a-f]{40}$")
ARCHIVE_REQUIREMENT = re.compile(
    r"^[A-Za-z0-9_.-]+ @ https://codeload\.github\.com/[^/\s]+/[^/\s]+/tar\.gz/"
    r"[0-9a-f]{40}#sha256=[0-9a-f]{64}$"
)
GIT_REVISION = re.compile(r"^[0-9a-f]{40}$")
CONDA_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$")
PACKAGE_FIELDS = ("torch", "torchaudio", "torchcodec", "transformers")
PYTORCH_FIELDS = ("torch", "torchaudio")
RUNTIME_FIELDS = ("torchcodec", "transformers")
RUNTIME_REQUIRED_FIELDS = (
    "name",
    "kind",
    "python",
    "cuda",
    "torch",
    "torchaudio",
    "torchcodec",
    "transformers",
    "torch_index",
    "installer",
    "verifier",
)
RUNTIME_ENTRY_FIELDS = frozenset(
    {
        "id",
        *RUNTIME_REQUIRED_FIELDS,
        "anytrain_extras",
        "anytrain_contracts",
        "conda_requirements",
        "no_build_isolation_requirements",
        "requirements",
        "source_trees",
    }
)
PROFILE_FIELDS = frozenset(
    {"id", "name", "status", "scope", "runtime", "external_sources", "blocker"}
)


def resolve_location(location: str | None = None) -> str:
    """Return the effective location: explicit argument, else ``LOCATION``, else default."""

    if location is not None:
        return location
    return os.environ.get("LOCATION") or DEFAULT_LOCATION


def merge_registry(
    default: Mapping[str, Any],
    overlay: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return ``default`` with the location overlay merged into it.

    Overlay ``runtimes`` / ``profiles`` are tables keyed by entry id and merge
    field-by-field onto the same-id default entry, so an overlay pin changes only
    the fields it names. List-valued fields replace the default list entirely; an
    unknown id adds a location-only entry and must then carry every required
    field.
    """

    merged = dict(default)
    if overlay is None:
        return merged
    if not isinstance(overlay, Mapping):
        raise TypeError("environment location overlay must be a table")
    for kind in ("runtimes", "profiles"):
        entries = overlay.get(kind)
        if entries is None:
            continue
        if not isinstance(entries, Mapping):
            raise TypeError(f"environment location overlay {kind} must be a table of entries")
        base = default.get(kind)
        if not isinstance(base, list):
            raise TypeError(f"environment registry {kind} must be an array")
        merged[kind] = _merge_entries(base, entries)
    return merged


def _merge_entries(base: list[Any], overlay: Mapping[str, Any]) -> list[Any]:
    merged = [dict(entry) if isinstance(entry, dict) else entry for entry in base]
    positions = {
        entry.get("id"): position
        for position, entry in enumerate(merged)
        if isinstance(entry, dict)
    }
    for entry_id, override in overlay.items():
        if not isinstance(override, Mapping):
            raise TypeError(f"environment location entry {entry_id!r} must be a table")
        position = positions.get(entry_id)
        if position is None:
            positions[entry_id] = len(merged)
            merged.append({**override, "id": entry_id})
        else:
            merged[position].update(override)
    return merged


def _payload(location: str) -> dict[str, Any]:
    with REGISTRY.open("rb") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise TypeError("environment registry must contain a table")
    overlay_path = LOCATIONS / f"{location}.yaml"
    if not overlay_path.is_file():
        return payload
    with overlay_path.open("rb") as handle:
        overlay = yaml.safe_load(handle)
    return merge_registry(payload, overlay or {})


def _resolve_registry(
    payload: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if payload.get("schema") != 2:
        raise ValueError("environment registry must use schema 2")
    runtime_entries = payload.get("runtimes")
    profile_entries = payload.get("profiles")
    if not isinstance(runtime_entries, list):
        raise TypeError("environment registry runtimes must be an array")
    if not isinstance(profile_entries, list):
        raise TypeError("environment registry profiles must be an array")

    runtimes: dict[str, dict[str, Any]] = {}
    for entry in runtime_entries:
        if not isinstance(entry, dict):
            raise TypeError("environment runtime must be a table")
        runtime_id = entry.get("id")
        if not isinstance(runtime_id, str) or not runtime_id:
            raise ValueError("environment runtime id must be a non-empty string")
        if runtime_id in runtimes:
            raise ValueError(f"duplicate environment runtime id: {runtime_id}")
        _validate_runtime(runtime_id, entry)
        runtimes[runtime_id] = dict(entry)

    profile_entries_by_id: dict[str, dict[str, Any]] = {}
    for entry in profile_entries:
        if not isinstance(entry, dict):
            raise TypeError("environment profile must be a table")
        profile_id = entry.get("id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("environment profile id must be a non-empty string")
        if profile_id in profile_entries_by_id:
            raise ValueError(f"duplicate environment profile id: {profile_id}")
        _validate_profile(profile_id, entry, runtimes)
        profile_entries_by_id[profile_id] = dict(entry)

    runtime_profiles = {
        runtime_id: tuple(
            profile_id
            for profile_id, profile in profile_entries_by_id.items()
            if profile["runtime"] == runtime_id
        )
        for runtime_id in runtimes
    }
    for runtime_id, profile_ids in runtime_profiles.items():
        if not profile_ids:
            raise ValueError(f"runtime {runtime_id!r} is not referenced by any profile")
        runtimes[runtime_id]["profiles"] = list(profile_ids)

    profiles: dict[str, dict[str, Any]] = {}
    for profile_id, entry in profile_entries_by_id.items():
        runtime_id = entry["runtime"]
        runtime = runtimes[runtime_id]
        resolved = dict(runtime)
        resolved.update(entry)
        resolved["runtime"] = runtime_id
        resolved["runtime_name"] = runtime["name"]
        resolved["runtime_installer"] = runtime["installer"]
        resolved["kind"] = runtime["kind"]
        resolved["profiles"] = list(runtime_profiles[runtime_id])
        resolved["incompatible"] = sorted(
            other_id
            for other_id, other in profile_entries_by_id.items()
            if other["runtime"] != runtime_id
        )
        profiles[profile_id] = resolved
    return runtimes, profiles


def load_runtimes(*, location: str | None = None) -> dict[str, dict[str, Any]]:
    """Return installable runtime closures keyed by runtime ID."""

    runtimes, _profiles = _resolve_registry(_payload(resolve_location(location)))
    return runtimes


def load_profiles(*, location: str | None = None) -> dict[str, dict[str, Any]]:
    """Return workflow profiles with their referenced runtime fields resolved."""

    _runtimes, profiles = _resolve_registry(_payload(resolve_location(location)))
    return profiles


def profiles_for_runtime(
    runtime_id: str, *, location: str | None = None
) -> tuple[str, ...]:
    """Return all workflow profiles that share one runtime closure."""

    runtime = load_runtimes(location=location).get(runtime_id)
    if runtime is None:
        raise ValueError(f"unknown environment runtime: {runtime_id}")
    return tuple(runtime["profiles"])


def _validate_runtime(runtime_id: str, runtime: dict[str, Any]) -> None:
    unknown = runtime.keys() - RUNTIME_ENTRY_FIELDS
    if unknown:
        raise ValueError(
            f"runtime {runtime_id!r} has unknown fields: {', '.join(sorted(unknown))}"
        )
    for field in RUNTIME_REQUIRED_FIELDS:
        value = runtime.get(field)
        if not isinstance(value, str):
            raise TypeError(f"runtime {runtime_id!r} field {field!r} must be a string")
        if field not in {"torchcodec", "transformers"} and not value:
            raise ValueError(f"runtime {runtime_id!r} field {field!r} must not be empty")
    if runtime.get("kind") not in KINDS:
        raise ValueError(f"runtime {runtime_id!r} has invalid kind")
    for field in (
        "anytrain_extras",
        "anytrain_contracts",
        "conda_requirements",
        "no_build_isolation_requirements",
        "requirements",
        "source_trees",
    ):
        value = runtime.get(field)
        if not isinstance(value, list):
            raise TypeError(f"runtime {runtime_id!r} field {field!r} must be an array")
        if field != "source_trees" and not all(
            isinstance(item, str) and item for item in value
        ):
            raise TypeError(f"runtime {runtime_id!r} field {field!r} must be a string array")
    _validate_requirements(runtime_id, runtime["requirements"])
    _validate_requirements(runtime_id, runtime["no_build_isolation_requirements"])
    missing_no_build = set(runtime["no_build_isolation_requirements"]) - set(
        runtime["requirements"]
    )
    if missing_no_build:
        raise ValueError(
            f"runtime {runtime_id!r} no-build-isolation requirements are not in "
            f"requirements: {sorted(missing_no_build)}"
        )
    _validate_conda_requirements(runtime_id, runtime["conda_requirements"])
    _validate_source_trees(runtime_id, runtime["source_trees"])
    for field in ("installer", "verifier"):
        path = (ROOT / runtime[field]).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError(f"runtime {runtime_id!r} references missing {field}: {runtime[field]}")
    if not runtime["torch_index"].startswith("https://"):
        raise ValueError(f"runtime {runtime_id!r} torch_index must be an HTTPS URL")


def _validate_profile(
    profile_id: str,
    profile: dict[str, Any],
    runtimes: dict[str, dict[str, Any]],
) -> None:
    unknown = profile.keys() - PROFILE_FIELDS
    if unknown:
        raise ValueError(
            f"profile {profile_id!r} has runtime-owned or unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    for field in ("name", "runtime"):
        if not isinstance(profile.get(field), str) or not profile[field]:
            raise TypeError(f"profile {profile_id!r} field {field!r} must be a non-empty string")
    if profile["runtime"] not in runtimes:
        raise ValueError(
            f"profile {profile_id!r} references unknown runtime: {profile['runtime']}"
        )
    if profile.get("status") not in STATUSES:
        raise ValueError(f"profile {profile_id!r} has invalid status")
    if profile.get("scope") not in SCOPES:
        raise ValueError(f"profile {profile_id!r} has invalid scope")
    for field in ("external_sources",):
        value = profile.get(field)
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            raise TypeError(f"profile {profile_id!r} field {field!r} must be a string array")
    if profile["status"] != "production" and not profile.get("blocker"):
        raise ValueError(f"profile {profile_id!r} must explain its non-production status")
    blocker = profile.get("blocker")
    if blocker is not None and (not isinstance(blocker, str) or not blocker):
        raise TypeError(f"profile {profile_id!r} field 'blocker' must be a non-empty string")


def _validate_requirements(runtime_id: str, requirements: list[str]) -> None:
    for requirement in requirements:
        if " @ " not in requirement:
            continue
        if " @ git+" in requirement:
            valid = GIT_REQUIREMENT.fullmatch(requirement) is not None
        else:
            valid = ARCHIVE_REQUIREMENT.fullmatch(requirement) is not None
        if not valid:
            raise ValueError(
                f"runtime {runtime_id!r} direct requirement must use a pinned HTTPS Git "
                f"revision or codeload archive with SHA-256: {requirement}"
            )


def _validate_conda_requirements(runtime_id: str, requirements: list[str]) -> None:
    for requirement in requirements:
        if CONDA_REQUIREMENT.fullmatch(requirement) is None:
            raise ValueError(
                f"runtime {runtime_id!r} Conda requirement must pin one exact "
                f"package version: {requirement}"
            )


def _validate_source_trees(runtime_id: str, trees: list[object]) -> None:
    for tree in trees:
        if not isinstance(tree, dict):
            raise TypeError(f"runtime {runtime_id!r} source_trees must contain tables")
        _validate_source_entry(runtime_id, tree, label="source tree")
        submodules = tree.get("submodules")
        if not isinstance(submodules, list):
            raise TypeError(
                f"runtime {runtime_id!r} source tree submodules must be an array"
            )
        for submodule in submodules:
            if not isinstance(submodule, dict):
                raise TypeError(
                    f"runtime {runtime_id!r} source tree submodules must contain tables"
                )
            _validate_source_entry(runtime_id, submodule, label="source submodule")


def _validate_source_entry(
    runtime_id: str,
    entry: dict[str, Any],
    *,
    label: str,
) -> None:
    required = ("environment", "marker", "revision") if label == "source tree" else (
        "path",
        "marker",
        "revision",
    )
    for field in required:
        value = entry.get(field)
        if not isinstance(value, str) or not value:
            raise TypeError(
                f"runtime {runtime_id!r} {label} field {field!r} must be a non-empty string"
            )
    if GIT_REVISION.fullmatch(entry["revision"]) is None:
        raise ValueError(
            f"runtime {runtime_id!r} {label} revision must contain 40 lowercase hex characters"
        )
    for field in ("marker", "path"):
        value = entry.get(field)
        if value is not None and (Path(value).is_absolute() or ".." in Path(value).parts):
            raise ValueError(
                f"runtime {runtime_id!r} {label} field {field!r} must be a safe relative path"
            )


def package_requirements(
    profile: dict[str, Any],
    fields: tuple[str, ...] | None = None,
    *,
    location: str | None = None,
) -> list[str]:
    """Build complete distribution requirements from profile specifiers.

    ``location`` is accepted so callers can thread one location through the whole
    registry API; the passed profile is already resolved, so it does not change
    the result.
    """

    requirements: list[str] = []
    for field in PACKAGE_FIELDS if fields is None else fields:
        specifier = profile[field]
        if specifier:
            requirements.append(f"{field}{specifier}")
    if fields is None:
        requirements.extend(profile["requirements"])
    return requirements


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("field")
    args = parser.parse_args()
    profile = load_profiles().get(args.profile)
    if profile is None:
        choices = ", ".join(load_profiles())
        raise SystemExit(f"unknown environment profile {args.profile!r}; choose one of: {choices}")
    value: object
    if args.field == "package_requirements":
        value = package_requirements(profile)
    elif args.field == "pytorch_requirements":
        value = package_requirements(profile, PYTORCH_FIELDS)
    elif args.field == "runtime_requirements":
        value = package_requirements(profile, RUNTIME_FIELDS)
    elif args.field not in profile:
        raise SystemExit(f"profile {args.profile!r} has no field {args.field!r}")
    else:
        value = profile[args.field]
    print(json.dumps(value) if isinstance(value, (list, dict)) else value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
