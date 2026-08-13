#!/usr/bin/env python3
"""Validate that the active Python prefix carries one verified profile."""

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
    expected = {
        "schema": 1,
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
