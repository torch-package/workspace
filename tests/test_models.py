from __future__ import annotations

import builtins
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from zhuyin.models import (
    MANIFEST_FILENAME,
    Artifact,
    ArtifactConflictError,
    ArtifactDownloadError,
    ArtifactState,
)

_ARTIFACT = Artifact(
    "test-model",
    "example/test-model",
    "0123456789abcdef0123456789abcdef01234567",
)


def _download(
    *,
    repo_id: str,
    revision: str,
    local_dir: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> str:
    del cache_dir, local_files_only
    Path(local_dir, "weights.bin").write_text(f"{repo_id}@{revision}")
    return local_dir


def _concurrent_ensure(root: str, queue: Any) -> None:
    def downloader(**kwargs: Any) -> str:
        with Path(root, "calls.txt").open("a") as stream:
            stream.write("download\n")
        time.sleep(0.1)
        return _download(**kwargs)

    try:
        queue.put(str(_ARTIFACT.ensure(root=root, downloader=downloader)))
    except Exception as exc:  # pragma: no cover - marshals worker failures
        queue.put(repr(exc))


def test_artifact_path_is_pure_and_honors_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "models"
    monkeypatch.setenv("MODELS_HOME", str(root))
    expected = root / _ARTIFACT.name / _ARTIFACT.revision

    assert _ARTIFACT.path() == expected
    assert _ARTIFACT.path(root=tmp_path / "other") == (
        tmp_path / "other" / _ARTIFACT.name / _ARTIFACT.revision
    )
    assert _ARTIFACT.path(path=tmp_path / "explicit") == tmp_path / "explicit"
    assert _ARTIFACT.status().state is ArtifactState.MISSING
    assert not root.exists()
    with pytest.raises(TypeError, match="cannot both"):
        _ARTIFACT.path(root=root, path=tmp_path / "explicit")


def test_custom_artifact_name_includes_repo_identity() -> None:
    revision = _ARTIFACT.revision
    first = Artifact.custom("test-model", "owner/first", revision)
    repeated = Artifact.custom("test-model", "owner/first", revision)
    second = Artifact.custom("test-model", "owner/second", revision)

    assert first == repeated
    assert first.name == (
        "test-model-custom-"
        + hashlib.sha256(b"owner/first").hexdigest()[:12]
    )
    assert first.name != second.name
    assert first.path(root=Path("models")) != second.path(root=Path("models"))


def test_import_path_and_status_never_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub":
            pytest.fail("read-only artifact operations must not import huggingface_hub")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)

    assert _ARTIFACT.path(root=tmp_path)
    assert _ARTIFACT.status(root=tmp_path).state is ArtifactState.MISSING


def test_artifact_first_download_and_repeat_are_idempotent(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def downloader(**kwargs: Any) -> str:
        calls.append(kwargs)
        return _download(**kwargs)

    first = _ARTIFACT.ensure(
        root=tmp_path,
        cache_dir=tmp_path / "cache",
        downloader=downloader,
    )
    repeated = _ARTIFACT.ensure(root=tmp_path, downloader=downloader)

    assert first == repeated == _ARTIFACT.path(root=tmp_path)
    assert first.joinpath("weights.bin").read_text() == (
        f"{_ARTIFACT.repo}@{_ARTIFACT.revision}"
    )
    assert _ARTIFACT.status(root=tmp_path).ready
    assert len(calls) == 1
    assert calls[0] == {
        "repo_id": _ARTIFACT.repo,
        "revision": _ARTIFACT.revision,
        "local_dir": calls[0]["local_dir"],
        "cache_dir": str((tmp_path / "cache").resolve()),
        "local_files_only": False,
    }


def test_artifact_existing_matching_snapshot_skips_downloader(tmp_path: Path) -> None:
    target = _ARTIFACT.ensure(root=tmp_path, downloader=_download)

    assert _ARTIFACT.ensure(
        root=tmp_path,
        downloader=lambda **_kwargs: pytest.fail("ready artifact must not download"),
    ) == target


def test_artifact_thread_concurrency_downloads_once(tmp_path: Path) -> None:
    calls = 0

    def downloader(**kwargs: Any) -> str:
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return _download(**kwargs)

    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = tuple(
            executor.map(
                lambda _index: _ARTIFACT.ensure(root=tmp_path, downloader=downloader),
                range(4),
            )
        )

    assert len(set(paths)) == 1
    assert calls == 1


def test_artifact_process_concurrency_downloads_once(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    workers = [
        context.Process(target=_concurrent_ensure, args=(str(tmp_path), queue))
        for _ in range(3)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)
        assert worker.exitcode == 0

    expected = str(_ARTIFACT.path(root=tmp_path))
    assert [queue.get(timeout=1) for _worker in workers] == [expected] * 3
    assert Path(tmp_path, "calls.txt").read_text().splitlines() == ["download"]


def test_failed_download_is_not_ready_and_can_recover(tmp_path: Path) -> None:
    def fail(**kwargs: Any) -> str:
        Path(kwargs["local_dir"], "partial.bin").write_bytes(b"partial")
        raise OSError("network failed")

    with pytest.raises(ArtifactDownloadError, match="failed to ensure online"):
        _ARTIFACT.ensure(root=tmp_path, downloader=fail)

    assert _ARTIFACT.status(root=tmp_path).state is ArtifactState.MISSING
    assert not tuple(tmp_path.rglob("*.download-*"))
    assert _ARTIFACT.ensure(root=tmp_path, downloader=_download).is_dir()


def test_offline_mode_is_explicit_and_failure_is_recoverable(tmp_path: Path) -> None:
    observed: list[bool] = []

    def unavailable(**kwargs: Any) -> str:
        observed.append(kwargs["local_files_only"])
        raise FileNotFoundError("not cached")

    with pytest.raises(ArtifactDownloadError, match="failed to ensure offline"):
        _ARTIFACT.ensure(
            root=tmp_path,
            local_files_only=True,
            downloader=unavailable,
        )

    assert observed == [True]
    assert _ARTIFACT.status(root=tmp_path).state is ArtifactState.MISSING


def test_incomplete_and_revision_mismatch_are_explicit_conflicts(tmp_path: Path) -> None:
    target = _ARTIFACT.path(root=tmp_path)
    target.mkdir(parents=True)
    target.joinpath("weights.bin").write_bytes(b"weights")

    assert _ARTIFACT.status(root=tmp_path).state is ArtifactState.INCOMPLETE
    with pytest.raises(ArtifactConflictError, match="no .workspace-model.json"):
        _ARTIFACT.ensure(root=tmp_path, downloader=_download)

    target.joinpath(MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema": 1,
                "name": _ARTIFACT.name,
                "repo": _ARTIFACT.repo,
                "revision": "f" * 40,
            }
        )
    )
    status = _ARTIFACT.status(root=tmp_path)
    assert status.state is ArtifactState.CONFLICT
    with pytest.raises(ArtifactConflictError, match="manifest identity differs"):
        _ARTIFACT.ensure(root=tmp_path, downloader=_download)


def test_explicit_path_requires_matching_workspace_manifest(tmp_path: Path) -> None:
    explicit = tmp_path / "external-snapshot"
    explicit.mkdir()
    explicit.joinpath("weights.bin").write_bytes(b"weights")

    with pytest.raises(ArtifactConflictError, match="no .workspace-model.json"):
        _ARTIFACT.ensure(
            path=explicit,
            downloader=lambda **_kwargs: pytest.fail(
                "an unmanifested explicit path must not be used or replaced"
            ),
        )
