#!/usr/bin/env python3
"""Validate that the active Python prefix supports a requested profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from .registry import load_profiles
except ImportError:
    from registry import load_profiles  # pyright: ignore[reportMissingImports]

MANIFEST = ".workspace-environment.json"


def validate(profile_id: str) -> dict[str, Any]:
    profiles = load_profiles()
    profile = profiles.get(profile_id)
    if profile is None:
        choices = ", ".join(profiles)
        raise RuntimeError(
            f"unknown WORKSPACE_PROFILE_ID {profile_id!r}; choose one of: {choices}"
        )

    path = Path(sys.prefix) / MANIFEST
    if not path.is_file():
        raise RuntimeError(
            f"WORKSPACE_PROFILE_ID={profile_id} requires verified manifest {path}; "
            "run the matching environments/profiles/<id>/install.sh first"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"workspace environment manifest must contain an object: {path}")
    schema = payload.get("schema")
    if schema == 1:
        expected = {
            "profile": profile_id,
            "status": profile["status"],
            "kind": profile["kind"],
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise RuntimeError(
                    f"workspace environment manifest {field}={payload.get(field)!r} "
                    f"does not match {value!r}: {path}"
                )
    elif schema == 2:
        runtime_id = profile["runtime"]
        if payload.get("runtime") != runtime_id:
            raise RuntimeError(
                f"workspace environment manifest runtime={payload.get('runtime')!r} "
                f"does not match {runtime_id!r} for profile {profile_id!r}: {path}"
            )
        manifest_profiles = payload.get("profiles")
        if not isinstance(manifest_profiles, list) or not all(
            isinstance(item, str) and item for item in manifest_profiles
        ):
            raise RuntimeError(
                f"workspace environment manifest profiles must be a string array: {path}"
            )
        if profile_id not in manifest_profiles:
            raise RuntimeError(
                f"workspace environment manifest runtime {runtime_id!r} does not list "
                f"profile {profile_id!r}: {path}"
            )
        if payload.get("kind") != profile["kind"]:
            raise RuntimeError(
                f"workspace environment manifest kind={payload.get('kind')!r} "
                f"does not match {profile['kind']!r}: {path}"
            )
    else:
        raise RuntimeError(
            f"workspace environment manifest schema={schema!r} is not supported: {path}"
        )
    recorded_python = payload.get("python")
    if not isinstance(recorded_python, str) or not recorded_python:
        raise RuntimeError(f"workspace environment manifest has no Python path: {path}")
    active_python = Path(sys.executable).resolve()
    if Path(recorded_python).resolve() != active_python:
        raise RuntimeError(
            f"workspace environment manifest Python {recorded_python!r} does not match "
            f"active Python {str(active_python)!r}: {path}"
        )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    args = parser.parse_args()
    validate(args.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
