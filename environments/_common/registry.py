#!/usr/bin/env python3
"""Read and validate the workspace runtime profile registry."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "environments.toml"
STATUSES = frozenset({"production", "probe", "legacy"})
SCOPES = frozenset({"producer", "training", "sidecar"})
KINDS = frozenset({"workspace", "sidecar"})
GIT_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+ @ git\+https://.+@[0-9a-f]{40}$")
GIT_REVISION = re.compile(r"^[0-9a-f]{40}$")
CONDA_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$")
PACKAGE_FIELDS = ("torch", "torchaudio", "torchcodec", "transformers")
PYTORCH_FIELDS = ("torch", "torchaudio")
RUNTIME_FIELDS = ("torchcodec", "transformers")


def load_profiles() -> dict[str, dict[str, Any]]:
    with REGISTRY.open("rb") as handle:
        payload = tomllib.load(handle)
    if payload.get("schema") != 1:
        raise ValueError("environment registry must use schema 1")
    entries = payload.get("profiles")
    if not isinstance(entries, list):
        raise TypeError("environment registry profiles must be an array")

    profiles: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("environment profile must be a table")
        profile_id = entry.get("id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("environment profile id must be a non-empty string")
        if profile_id in profiles:
            raise ValueError(f"duplicate environment profile id: {profile_id}")
        _validate_profile(profile_id, entry)
        profiles[profile_id] = entry
    for profile_id, profile in profiles.items():
        incompatible = set(profile["incompatible"])
        unknown = incompatible.difference(profiles)
        if unknown:
            raise ValueError(
                f"profile {profile_id!r} references unknown incompatible profiles: "
                f"{', '.join(sorted(unknown))}"
            )
        if profile_id in incompatible:
            raise ValueError(f"profile {profile_id!r} cannot be incompatible with itself")
        asymmetric = {
            other for other in incompatible if profile_id not in profiles[other]["incompatible"]
        }
        if asymmetric:
            raise ValueError(
                f"profile {profile_id!r} has asymmetric incompatible profiles: "
                f"{', '.join(sorted(asymmetric))}"
            )
    return profiles


def _validate_profile(profile_id: str, profile: dict[str, Any]) -> None:
    for field in (
        "name",
        "python",
        "cuda",
        "torch",
        "torchaudio",
        "torchcodec",
        "transformers",
        "torch_index",
        "installer",
        "verifier",
    ):
        if not isinstance(profile.get(field), str):
            raise TypeError(f"profile {profile_id!r} field {field!r} must be a string")
    if profile.get("status") not in STATUSES:
        raise ValueError(f"profile {profile_id!r} has invalid status")
    if profile.get("scope") not in SCOPES:
        raise ValueError(f"profile {profile_id!r} has invalid scope")
    if profile.get("kind") not in KINDS:
        raise ValueError(f"profile {profile_id!r} has invalid kind")
    for field in (
        "anytrain_extras",
        "conda_requirements",
        "requirements",
        "external_sources",
        "incompatible",
        "source_trees",
    ):
        value = profile.get(field)
        if not isinstance(value, list):
            raise TypeError(f"profile {profile_id!r} field {field!r} must be an array")
        if field != "source_trees" and not all(
            isinstance(item, str) and item for item in value
        ):
            raise TypeError(f"profile {profile_id!r} field {field!r} must be a string array")
    for requirement in profile["requirements"]:
        if " @ git+" in requirement and GIT_REQUIREMENT.fullmatch(requirement) is None:
            raise ValueError(
                f"profile {profile_id!r} Git requirement must use HTTPS and a 40-character revision: "
                f"{requirement}"
            )
    for requirement in profile["conda_requirements"]:
        if CONDA_REQUIREMENT.fullmatch(requirement) is None:
            raise ValueError(
                f"profile {profile_id!r} Conda requirement must pin one exact "
                f"package version: {requirement}"
            )
    for field in ("installer", "verifier"):
        path = (ROOT / profile[field]).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError(f"profile {profile_id!r} references missing {field}: {profile[field]}")
    if not profile["torch_index"].startswith("https://"):
        raise ValueError(f"profile {profile_id!r} torch_index must be an HTTPS URL")
    _validate_source_trees(profile_id, profile["source_trees"])
    if profile["status"] != "production" and not profile.get("blocker"):
        raise ValueError(f"profile {profile_id!r} must explain its non-production status")


def _validate_source_trees(profile_id: str, trees: list[object]) -> None:
    for tree in trees:
        if not isinstance(tree, dict):
            raise TypeError(f"profile {profile_id!r} source_trees must contain tables")
        _validate_source_entry(profile_id, tree, label="source tree")
        submodules = tree.get("submodules")
        if not isinstance(submodules, list):
            raise TypeError(
                f"profile {profile_id!r} source tree submodules must be an array"
            )
        for submodule in submodules:
            if not isinstance(submodule, dict):
                raise TypeError(
                    f"profile {profile_id!r} source tree submodules must contain tables"
                )
            _validate_source_entry(profile_id, submodule, label="source submodule")


def _validate_source_entry(
    profile_id: str,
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
                f"profile {profile_id!r} {label} field {field!r} must be a non-empty string"
            )
    if GIT_REVISION.fullmatch(entry["revision"]) is None:
        raise ValueError(
            f"profile {profile_id!r} {label} revision must contain 40 lowercase hex characters"
        )
    for field in ("marker", "path"):
        value = entry.get(field)
        if value is not None and (Path(value).is_absolute() or ".." in Path(value).parts):
            raise ValueError(
                f"profile {profile_id!r} {label} field {field!r} must be a safe relative path"
            )


def package_requirements(
    profile: dict[str, Any],
    fields: tuple[str, ...] | None = None,
) -> list[str]:
    """Build complete distribution requirements from profile specifiers."""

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
