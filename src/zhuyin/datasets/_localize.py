"""Mirror materialized-store metadata onto local disk for read isolation.

Reading store manifests over NFS can surface transient corruption as
``SystemError`` from CPython internals while decoding freshly-read parquet
rows. When ``ZHUYIN_STORE_MIRROR_HOME`` names a writable local directory,
``TokenizedView.open()`` reads from a mirror of the store instead: every file
is copied except view ``shards/`` payload directories, which are symlinked
back to the source store so payload reads still stream from the original
location. Both plain stores (``samples.parquet`` at the root) and segment
catalog stores (``catalog.json`` plus committed segment stores under
``segments/``) are supported; catalog fingerprints track ``catalog.json``.

Mirrors are content-versioned by the manifest fingerprint: any store change
syncs into a fresh sibling directory, and a ``.localized`` marker written
last keeps readers from observing a partially synced mirror. Mirroring
targets frozen committed stores; live-follow readers (``open_live()``) and
write paths (``produce()``) bypass it entirely.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR_HOME_ENV = "ZHUYIN_STORE_MIRROR_HOME"
_MARKER = ".localized"
_SYNC_LOCK_SUFFIX = ".sync.lock"
_VERSION_KEEP_SECONDS = 7 * 86400
_COPY_WORKERS = 32

_log = logging.getLogger(__name__)


def mirrored_store_root(root: Path) -> Path:
    """Return the local manifest mirror for ``root``, syncing it when stale.

    Return ``root`` unchanged when mirroring is disabled or ``root`` is not a
    materialized store yet, so the store opener keeps owning its own errors.
    """

    home = os.environ.get(MIRROR_HOME_ENV)
    if home is None:
        return root
    if not home:
        raise ValueError(f"{MIRROR_HOME_ENV} must not be empty.")
    source = root.expanduser()
    fingerprint = _version_fingerprint(source)
    if fingerprint is None:
        return root
    identity = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:16]
    mirror = Path(home).expanduser() / identity / fingerprint
    if (mirror / _MARKER).is_file():
        return mirror
    _sync(source, mirror)
    return mirror


def _version_fingerprint(source: Path) -> str | None:
    for name in ("samples.parquet", "catalog.json"):
        try:
            stat = (source / name).stat()
        except FileNotFoundError:
            continue
        return f"{name}-{stat.st_size}-{stat.st_mtime_ns}"
    return None


def _sync(source: Path, mirror: Path) -> None:
    started = time.monotonic()
    mirror.parent.mkdir(parents=True, exist_ok=True)
    lock_path = mirror.parent / f"{mirror.name}{_SYNC_LOCK_SUFFIX}"
    with open(lock_path, "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (mirror / _MARKER).is_file():
            return
        copies = _mirror_tree(source, mirror)
        (mirror / _MARKER).touch()
    _log.info(
        "store mirror synced %s -> %s files=%d seconds=%.1f",
        source,
        mirror,
        copies,
        time.monotonic() - started,
    )
    _gc_versions(mirror.parent, keep=mirror.name)


def _mirror_tree(source: Path, mirror: Path) -> int:
    copies: list[tuple[Path, Path]] = []
    for dirpath, dirnames, filenames in os.walk(source):
        target_dir = mirror / Path(dirpath).relative_to(source)
        target_dir.mkdir(parents=True, exist_ok=True)
        kept = []
        for name in dirnames:
            if name == "shards":
                _link_shards(Path(dirpath) / name, target_dir / name)
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            if name.endswith(".lock"):
                continue
            copies.append((Path(dirpath) / name, target_dir / name))
    with ThreadPoolExecutor(max_workers=_COPY_WORKERS) as pool:
        list(pool.map(_copy_file_star, copies))
    return len(copies)


def _copy_file_star(pair: tuple[Path, Path]) -> None:
    _copy_file(*pair)


def _copy_file(source: Path, target: Path) -> None:
    tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _link_shards(source: Path, target: Path) -> None:
    if target.is_symlink() and Path(os.readlink(target)) == source:
        return
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)
    os.symlink(source, target)


def _gc_versions(store_dir: Path, *, keep: str) -> None:
    # Only versions older than the keep window are removed: a running job may
    # still hold a previous mirror open, and an in-progress sync is never old.
    cutoff = time.time() - _VERSION_KEEP_SECONDS
    for child in store_dir.iterdir():
        if child.name == keep or child.name == f"{keep}{_SYNC_LOCK_SUFFIX}":
            continue
        try:
            if child.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


__all__ = [
    "MIRROR_HOME_ENV",
    "mirrored_store_root",
]
