from __future__ import annotations

import builtins
import hashlib
import json
import multiprocessing
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from zhuyin.models import (
    MANIFEST_FILENAME,
    Artifact,
    ArtifactConflictError,
    ArtifactDownloadError,
    ArtifactState,
)
from zhuyin.models import _huggingface_download

_ARTIFACT = Artifact(
    "test-model",
    "example/test-model",
    "0123456789abcdef0123456789abcdef01234567",
)


def test_offline_huggingface_download_copies_resolved_cache_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "cache" / "snapshot"
    snapshot.mkdir(parents=True)
    snapshot.joinpath("weights.bin").write_bytes(b"weights")
    destination = tmp_path / "staging"
    calls: list[dict[str, object]] = []

    def snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))

    assert _huggingface_download(
        repo_id=_ARTIFACT.repo,
        revision=_ARTIFACT.revision,
        local_dir=str(destination),
        cache_dir=str(tmp_path / "cache"),
        local_files_only=True,
    ) == str(destination)
    assert destination.joinpath("weights.bin").read_bytes() == b"weights"
    assert calls == [
        {
            "repo_id": _ARTIFACT.repo,
            "revision": _ARTIFACT.revision,
            "cache_dir": str(tmp_path / "cache"),
            "local_files_only": True,
        }
    ]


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


def _concurrent_ensure(
    root: str,
    results: Any,
    attempts: Any,
    download_started: Any,
    release_download: Any,
) -> None:
    def downloader(**kwargs: Any) -> str:
        with Path(root, "calls.txt").open("a") as stream:
            stream.write("download\n")
        download_started.set()
        release_download.wait()
        return _download(**kwargs)

    attempts.put(os.getpid())
    try:
        result = str(_ARTIFACT.ensure(root=root, downloader=downloader))
        results.put(("ok", result))
    except Exception as exc:  # pragma: no cover - marshals worker failures
        results.put(("error", repr(exc)))


def _thread_concurrent_ensure(root: str, results: Any) -> None:
    calls = 0
    call_lock = threading.Lock()
    ready = threading.Barrier(5)
    download_started = threading.Event()
    release_download = threading.Event()

    def downloader(**kwargs: Any) -> str:
        nonlocal calls
        with call_lock:
            calls += 1
        download_started.set()
        release_download.wait()
        return _download(**kwargs)

    def ensure() -> Path:
        ready.wait()
        return _ARTIFACT.ensure(root=root, downloader=downloader)

    deadline = time.monotonic() + 20.0
    executor = ThreadPoolExecutor(max_workers=4)
    futures = [executor.submit(ensure) for _index in range(4)]
    try:
        ready.wait(_remaining(deadline))
        if not download_started.wait(_remaining(deadline)):
            raise AssertionError("download did not start")
        release_download.set()
        paths = tuple(future.result(_remaining(deadline)) for future in futures)
    finally:
        release_download.set()
        ready.abort()
        executor.shutdown(wait=True, cancel_futures=True)
    results.put((tuple(str(path) for path in paths), calls))


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _queue_get(channel: Any, deadline: float, description: str) -> Any:
    try:
        return channel.get(timeout=_remaining(deadline))
    except queue.Empty as exc:
        raise AssertionError(f"timed out waiting for {description}") from exc


def _cleanup_processes(workers: list[Any]) -> None:
    for worker in workers:
        if worker.is_alive():
            worker.terminate()
    deadline = time.monotonic() + 5.0
    for worker in workers:
        worker.join(_remaining(deadline))
    for worker in workers:
        if worker.is_alive():
            worker.kill()
    for worker in workers:
        worker.join()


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


def test_default_huggingface_download_uses_cache_then_copies_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "hub" / "snapshots" / _ARTIFACT.revision
    snapshot.mkdir(parents=True)
    snapshot.joinpath("weights.bin").write_bytes(b"weights")
    calls: list[dict[str, Any]] = []

    def snapshot_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(snapshot)

    huggingface_hub = ModuleType("huggingface_hub")
    huggingface_hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    cache_dir = tmp_path / "cache"

    target = _ARTIFACT.ensure(root=tmp_path / "models", cache_dir=cache_dir)

    assert target.joinpath("weights.bin").read_bytes() == b"weights"
    assert calls == [
        {
            "repo_id": _ARTIFACT.repo,
            "revision": _ARTIFACT.revision,
            "cache_dir": str(cache_dir.resolve()),
            "local_files_only": False,
        }
    ]


def test_huggingface_local_dir_metadata_is_not_payload(tmp_path: Path) -> None:
    def cache_only(**kwargs: Any) -> str:
        metadata = Path(kwargs["local_dir"], ".cache", "huggingface", "download")
        metadata.mkdir(parents=True)
        metadata.joinpath("weights.bin.metadata").write_text("metadata")
        return kwargs["local_dir"]

    with pytest.raises(ArtifactDownloadError) as error:
        _ARTIFACT.ensure(root=tmp_path, downloader=cache_only)

    assert "no model payload" in str(error.value.__cause__)
    assert _ARTIFACT.status(root=tmp_path).state is ArtifactState.MISSING


def test_existing_huggingface_metadata_does_not_make_artifact_ready(
    tmp_path: Path,
) -> None:
    target = _ARTIFACT.path(root=tmp_path)
    target.joinpath(".cache", "huggingface").mkdir(parents=True)
    target.joinpath(".cache", "huggingface", "metadata.json").write_text("{}")
    target.joinpath(MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema": 1,
                "name": _ARTIFACT.name,
                "repo": _ARTIFACT.repo,
                "revision": _ARTIFACT.revision,
            }
        )
    )

    status = _ARTIFACT.status(root=tmp_path)

    assert status.state is ArtifactState.INCOMPLETE
    assert "no model payload" in (status.detail or "")


def test_huggingface_local_dir_metadata_is_removed_before_publish(
    tmp_path: Path,
) -> None:
    def download(**kwargs: Any) -> str:
        local_dir = Path(kwargs["local_dir"])
        local_dir.joinpath(".cache", "huggingface").mkdir(parents=True)
        local_dir.joinpath(".cache", "huggingface", "metadata.json").write_text("{}")
        local_dir.joinpath("weights.bin").write_bytes(b"weights")
        return kwargs["local_dir"]

    target = _ARTIFACT.ensure(root=tmp_path, downloader=download)

    assert _ARTIFACT.status(root=tmp_path).ready
    assert not target.joinpath(".cache").exists()


def test_artifact_existing_matching_snapshot_skips_downloader(tmp_path: Path) -> None:
    target = _ARTIFACT.ensure(root=tmp_path, downloader=_download)

    assert _ARTIFACT.ensure(
        root=tmp_path,
        downloader=lambda **_kwargs: pytest.fail("ready artifact must not download"),
    ) == target


def test_artifact_thread_concurrency_downloads_once(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    worker = context.Process(
        target=_thread_concurrent_ensure,
        args=(str(tmp_path), results),
    )
    deadline = time.monotonic() + 30.0
    timed_out = False
    probe_result: Any | None = None
    started: list[Any] = []
    try:
        worker.start()
        started.append(worker)
        worker.join(_remaining(deadline))
        timed_out = worker.is_alive()
        if not timed_out:
            assert worker.exitcode == 0
            probe_result = _queue_get(
                results,
                deadline,
                "thread-concurrency probe result",
            )
    finally:
        _cleanup_processes(started)
        results.close()
        results.join_thread()

    assert not timed_out, "thread-concurrency probe exceeded the hard deadline"
    assert probe_result is not None
    paths, calls = probe_result
    assert len(set(paths)) == 1
    assert calls == 1


def test_artifact_process_concurrency_downloads_once(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    attempts = context.Queue()
    download_started = context.Event()
    release_download = context.Event()
    workers = [
        context.Process(
            target=_concurrent_ensure,
            args=(
                str(tmp_path),
                results,
                attempts,
                download_started,
                release_download,
            ),
        )
        for _ in range(3)
    ]
    started: list[Any] = []
    deadline = time.monotonic() + 30.0
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        attempt_pids = {
            _queue_get(attempts, deadline, "artifact worker startup")
            for _worker in workers
        }
        assert len(attempt_pids) == len(workers)
        assert download_started.wait(_remaining(deadline)), "download did not start"
        release_download.set()
        for worker in workers:
            worker.join(_remaining(deadline))

        alive = [worker.pid for worker in workers if worker.is_alive()]
        assert not alive, f"artifact workers exceeded the deadline: {alive}"
        assert [worker.exitcode for worker in workers] == [0] * len(workers)

        expected = ("ok", str(_ARTIFACT.path(root=tmp_path)))
        assert [
            _queue_get(results, deadline, "artifact worker result")
            for _worker in workers
        ] == [expected] * len(workers)
        assert Path(tmp_path, "calls.txt").read_text().splitlines() == ["download"]
    finally:
        release_download.set()
        _cleanup_processes(started)
        for channel in (attempts, results):
            channel.close()
            channel.join_thread()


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
