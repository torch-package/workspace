"""Filesystem primitives owned by the workspace S2ST catalog."""

from __future__ import annotations

import fcntl
import os
import tempfile
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import TextIO

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class FileLockError(RuntimeError):
    pass


class FileLock:
    def __init__(
        self,
        path: Path,
        *,
        wait_timeout: float | None = None,
        poll_interval: float = 0.2,
    ) -> None:
        self.path = path
        self.wait_timeout = _optional_positive_float("wait_timeout", wait_timeout)
        self.poll_interval = _positive_float("poll_interval", poll_interval)
        self.file: TextIO | None = None

    def __enter__(self) -> FileLock:
        deadline = (
            None
            if self.wait_timeout is None
            else time.monotonic() + self.wait_timeout
        )
        while True:
            try:
                return self._acquire()
            except FileLockError as error:
                if deadline is None:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for file lock: {self.path}"
                    ) from error
                time.sleep(min(self.poll_interval, remaining))

    def _acquire(self) -> FileLock:
        lock = _thread_lock(self.path)
        if not lock.acquire(blocking=False):
            raise FileLockError(f"File lock is already held: {self.path}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.path.open("a+", encoding="utf-8")
            try:
                fcntl.flock(
                    self.file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as error:
                raise FileLockError(
                    f"File lock is already held: {self.path}"
                ) from error
            return self
        except Exception:
            if self.file is not None:
                self.file.close()
                self.file = None
            lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.file is not None:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
            self.file.close()
            self.file = None
        _thread_lock(self.path).release()


def atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            delete=False,
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        ) as file:
            temporary = Path(file.name)
            file.write(text.encode())
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    except Exception:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise


def _fsync_directory(path: Path) -> None:
    flags = getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, os.O_RDONLY | flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        if key not in _LOCKS:
            _LOCKS[key] = threading.Lock()
        return _LOCKS[key]


def _optional_positive_float(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    return _positive_float(name, value)


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


__all__ = ["FileLock", "atomic_write_text"]
