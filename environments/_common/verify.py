#!/usr/bin/env python3
"""Verify one installed runtime and write its supported profile manifest."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from datetime import UTC
except ImportError:  # Python 3.10
    from datetime import timezone

    UTC = timezone.utc  # noqa: UP017

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

try:
    from .registry import load_profiles
except ImportError:
    from registry import load_profiles  # pyright: ignore[reportMissingImports]

PACKAGE_FIELDS = {
    "torch": "torch",
    "torchaudio": "torchaudio",
    "torchcodec": "torchcodec",
    "transformers": "transformers",
}
GIT_URL = re.compile(r"^git\+https://.+@(?P<revision>[0-9a-f]{40})$")
ARCHIVE_URL = re.compile(
    r"^https://codeload\.github\.com/[^/]+/[^/]+/tar\.gz/"
    r"(?P<revision>[0-9a-f]{40})#sha256=(?P<sha256>[0-9a-f]{64})$"
)
INSTALLED_ARCHIVE_URLS = (
    re.compile(
        r"^https://codeload\.github\.com/[^/]+/[^/]+/tar\.gz/"
        r"(?P<revision>[0-9a-f]{40})$"
    ),
    re.compile(
        r"^https://github\.com/[^/]+/[^/]+/archive/"
        r"(?P<revision>[0-9a-f]{40})\.tar\.gz$"
    ),
)


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"required distribution is not installed: {distribution}") from exc


def _check(distribution: str, specifier: str) -> str:
    installed = _version(distribution)
    if specifier and Version(installed) not in SpecifierSet(specifier):
        raise RuntimeError(f"{distribution} {installed} does not satisfy {specifier}")
    return installed


def _check_requirement(requirement: Requirement) -> str:
    installed = _check(requirement.name, str(requirement.specifier))
    if requirement.url is None:
        return installed
    metadata = importlib.metadata.distribution(requirement.name).read_text("direct_url.json")
    if metadata is None:
        raise RuntimeError(
            f"{requirement.name} must be installed from {requirement.url}, but direct_url.json is missing"
        )
    payload = json.loads(metadata)
    archive = ARCHIVE_URL.fullmatch(requirement.url)
    if archive is not None:
        _check_archive_identity(requirement.name, archive, payload)
        return installed
    match = GIT_URL.fullmatch(requirement.url)
    if match is None:
        raise RuntimeError(
            f"direct requirement for {requirement.name} must use a pinned Git revision "
            "or codeload archive with SHA-256"
        )
    vcs = payload.get("vcs_info")
    observed = vcs.get("commit_id") if isinstance(vcs, dict) else None
    expected = match.group("revision")
    if observed != expected:
        raise RuntimeError(
            f"{requirement.name} source revision {observed!r} does not match {expected!r}"
        )
    return installed


def _check_archive_identity(
    distribution: str,
    expected: re.Match[str],
    payload: Any,
) -> None:
    observed_url = payload.get("url") if isinstance(payload, dict) else None
    observed_revision = None
    if isinstance(observed_url, str):
        for pattern in INSTALLED_ARCHIVE_URLS:
            match = pattern.fullmatch(observed_url)
            if match is not None:
                observed_revision = match.group("revision")
                break
    expected_revision = expected.group("revision")
    if observed_revision != expected_revision:
        raise RuntimeError(
            f"{distribution} source revision {observed_revision!r} "
            f"does not match {expected_revision!r}"
        )

    archive_info = payload.get("archive_info") if isinstance(payload, dict) else None
    hashes = archive_info.get("hashes") if isinstance(archive_info, dict) else None
    observed_sha256 = hashes.get("sha256") if isinstance(hashes, dict) else None
    if observed_sha256 is None and isinstance(archive_info, dict):
        legacy_hash = archive_info.get("hash")
        if isinstance(legacy_hash, str) and legacy_hash.startswith("sha256="):
            observed_sha256 = legacy_hash.removeprefix("sha256=")
    expected_sha256 = expected.group("sha256")
    if observed_sha256 != expected_sha256:
        raise RuntimeError(
            f"{distribution} archive SHA-256 {observed_sha256!r} "
            f"does not match {expected_sha256!r}"
        )


def verify(profile_id: str) -> dict[str, Any]:
    profile = load_profiles().get(profile_id)
    if profile is None:
        raise ValueError(f"unknown environment profile: {profile_id}")

    runtime_id = profile["runtime"]
    versions: dict[str, str] = {}
    versions["python"] = platform.python_version()
    if Version(versions["python"]) not in SpecifierSet(profile["python"]):
        raise RuntimeError(f"Python {versions['python']} does not satisfy {profile['python']}")
    for field, distribution in PACKAGE_FIELDS.items():
        specifier = profile[field]
        if specifier:
            versions[distribution] = _check(distribution, specifier)
    for requirement in profile["conda_requirements"]:
        name, expected = requirement.split("==", maxsplit=1)
        observed = _conda_version(Path(sys.prefix), name)
        if observed != expected:
            raise RuntimeError(
                f"Conda package {name} {observed} does not satisfy =={expected}"
            )
        versions[name] = observed
    if profile["torchcodec"]:
        importlib.import_module("torchcodec")
    for raw_requirement in profile["requirements"]:
        requirement = Requirement(raw_requirement)
        versions[requirement.name] = _check_requirement(requirement)
    if profile["anytrain_contracts"]:
        from anytrain.tts.environments import environment_contract

        for contract_id in profile["anytrain_contracts"]:
            environment_contract(contract_id).validate()

    import torch

    cuda = torch.version.cuda
    if cuda is None or Version(cuda) not in SpecifierSet(profile["cuda"]):
        raise RuntimeError(f"Torch CUDA {cuda!r} does not satisfy {profile['cuda']}")
    versions["cuda"] = cuda

    sources = [_verify_source_tree(runtime_id, source) for source in profile["source_trees"]]

    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    report: dict[str, Any] = {
        "schema": 2,
        "runtime": runtime_id,
        "profiles": profile["profiles"],
        "requested_profile": profile_id,
        "kind": profile["kind"],
        "verified_at": datetime.now(UTC).isoformat(),
        "python": str(Path(sys.executable).resolve()),
        "versions": versions,
    }
    if sources:
        report["sources"] = sources
    return report


def _conda_version(prefix: Path, name: str) -> str:
    metadata_root = prefix / "conda-meta"
    matches: list[str] = []
    for path in metadata_root.glob(f"{name}-*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("name") == name and isinstance(payload.get("version"), str):
            matches.append(payload["version"])
    if len(matches) != 1:
        raise RuntimeError(
            f"required Conda package {name!r} has {len(matches)} installed records "
            f"under {metadata_root}"
        )
    return matches[0]


def _verify_source_tree(runtime_id: str, source: dict[str, Any]) -> dict[str, Any]:
    import os

    variable = source["environment"]
    raw_root = os.environ.get(variable)
    if raw_root is None:
        raise RuntimeError(f"{runtime_id} verification requires {variable}")
    root = Path(raw_root).resolve()
    _verify_marker(root, source["marker"], label=variable)
    revision = _git_revision(root, label=variable)
    expected = source["revision"]
    if revision != expected:
        raise RuntimeError(
            f"{runtime_id} source revision {revision!r} does not match {expected!r}"
        )

    submodules: list[dict[str, str]] = []
    for submodule in source["submodules"]:
        path = root / submodule["path"]
        label = f"{variable}/{submodule['path']}"
        _verify_marker(path, submodule["marker"], label=label)
        gitlink = _gitlink_revision(root, submodule["path"], label=label)
        expected = submodule["revision"]
        if gitlink != expected:
            raise RuntimeError(
                f"{runtime_id} source submodule {submodule['path']!r} gitlink "
                f"{gitlink!r} does not match {expected!r}"
            )
        observed = _git_revision(path, label=label)
        if observed != expected:
            raise RuntimeError(
                f"{runtime_id} source submodule {submodule['path']!r} revision "
                f"{observed!r} does not match {expected!r}"
            )
        submodules.append(
            {
                "path": submodule["path"],
                "gitlink_revision": gitlink,
                "revision": observed,
            }
        )
    return {
        "environment": variable,
        "root": str(root),
        "revision": revision,
        "submodules": submodules,
    }


def _verify_marker(root: Path, marker: str, *, label: str) -> None:
    if not (root / marker).exists():
        raise RuntimeError(f"{label} is not a valid source tree: {root}")


def _git_revision(root: Path, *, label: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{label} is not a readable Git checkout: {root}") from exc


def _gitlink_revision(root: Path, path: str, *, label: str) -> str:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(root), "ls-tree", "HEAD", "--", path],
            text=True,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{label} gitlink is not readable from {root}") from exc
    fields = output.split(None, 3)
    if len(fields) != 4 or fields[0] != "160000" or fields[1] != "commit":
        raise RuntimeError(f"{label} is not recorded as a Git submodule in {root}")
    return fields[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(args.profile)
    output = args.output or Path(sys.prefix) / ".workspace-environment.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
