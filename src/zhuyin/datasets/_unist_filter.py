"""Offline UniST selection publication and static random-access reading."""

from __future__ import annotations

import hashlib
import json
import mmap
import operator
import os
import shutil
import struct
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from anydataset.dataset import MapStyleABC

from zhuyin.env import datasets_home

UNIST_FILTER_REVISION = "all-fields-nonempty-v2"
UNIST_RELEASE_REPOSITORY = "torch-package/workspace"
UNIST_RELEASE_TAG = "unist-filter-all-fields-nonempty-v2"
UNIST_RELEASE_ASSET = "unist-filter-all-fields-nonempty-v2.zip"
_RELEASE_PAYLOAD = "unist-filter-all-fields-nonempty-v2.tar.xz"
_FORMAT_VERSION = 1
_UINT32_SIZE = 4
_INDEX_NAME = "indices.u32"
_MANIFEST_NAME = "manifest.json"
_TOKEN_FIELDS = (
    "source_glm",
    "target_glm",
    "source_bicodec",
    "target_bicodec",
    "bicodec_global",
)
_TEXT_AND_LANGUAGE_FIELDS = (
    "transcription",
    "translation",
    "src_lang",
    "tgt_lang",
)
_REQUIRED_FIELDS = _TOKEN_FIELDS + _TEXT_AND_LANGUAGE_FIELDS
_ASSET_MANIFEST_NAME = "manifest.json"


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return False


def all_fields_nonempty(row: Any) -> bool:
    """Return whether every field required by the UniST parser is populated."""

    if not isinstance(row, Mapping):
        raise TypeError("UniST filter rows must be mappings.")
    return all(_nonempty(row.get(name)) for name in _REQUIRED_FIELDS)


@dataclass(frozen=True)
class PublishedManifest:
    """Small immutable contract for one published UniST index."""

    split: str
    revision: str
    source_spec_id: str
    total_count: int
    accepted_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "format_version": _FORMAT_VERSION,
            "filter_revision": UNIST_FILTER_REVISION,
            "split": self.split,
            "revision": self.revision,
            "source_spec_id": self.source_spec_id,
            "total_count": self.total_count,
            "accepted_count": self.accepted_count,
            "index_dtype": "uint32-le",
        }


@dataclass(frozen=True)
class AssetFile:
    """Integrity metadata for one file in the distributed asset."""

    path: str
    size: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


class PublishedSelection(MapStyleABC):
    """Map-style view backed by a durable, memory-mapped index file."""

    def __init__(self, dataset: Any, index_path: Path, count: int) -> None:
        self._dataset = dataset
        self._index_path = index_path
        self._closed = False
        self._file = None
        self._indices = None
        try:
            self._file = index_path.open("rb")
            if count > 0:
                self._indices = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size != count * _UINT32_SIZE:
                raise ValueError("UniST index file size does not match its manifest.")
            self._count = count
        except BaseException:
            self.close()
            raise

    @property
    def dataset(self) -> Any:
        self._ensure_open()
        return self._dataset

    @property
    def index_path(self) -> Path:
        return self._index_path

    def __len__(self) -> int:
        self._ensure_open()
        return self._count

    def __getitem__(self, index: int) -> Any:
        self._ensure_open()
        return self._dataset[self._source_index(index)]

    def __getitems__(self, indexes: list[int]) -> list[Any]:
        return [self[index] for index in indexes]

    def cost_row(self, index: int) -> Any:
        return self._dataset.cost_row(self._source_index(index))

    def global_index(self, index: int) -> int:
        return self._source_index(index)

    def sample_id(self, index: int) -> str:
        return self._dataset.sample_id(self._source_index(index))

    def universe_id(self) -> str:
        return f"unist-selection:{self._dataset.spec.id}:{UNIST_FILTER_REVISION}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._indices is not None:
            self._indices.close()
        if self._file is not None:
            self._file.close()
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> PublishedSelection:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _source_index(self, index: int) -> int:
        self._ensure_open()
        position = operator.index(index)
        position = position if position >= 0 else self._count + position
        if position < 0 or position >= self._count:
            raise IndexError("UniST published selection index out of range.")
        assert self._indices is not None
        return struct.unpack_from("<I", self._indices, position * _UINT32_SIZE)[0]

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("UniST published selection is closed.")


def _root(split: str, revision: str) -> Path:
    if split not in {"train", "validation", "test"}:
        raise ValueError("UniST split must be one of: test, train, validation.")
    digest = hashlib.sha256(revision.encode("utf-8")).hexdigest()[:16]
    return datasets_home() / "unist" / UNIST_FILTER_REVISION / digest / split


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_manifest_path() -> Path:
    return datasets_home() / "unist" / UNIST_FILTER_REVISION / _ASSET_MANIFEST_NAME


def _asset_file(path: Path, relative: str) -> AssetFile:
    return AssetFile(relative, path.stat().st_size, _sha256(path))


def _copy_file(source: Path, *, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _release_url() -> str:
    return (
        f"https://github.com/{UNIST_RELEASE_REPOSITORY}/releases/download/"
        f"{UNIST_RELEASE_TAG}/{UNIST_RELEASE_ASSET}"
    )


def _release_api_url() -> str:
    return (
        f"https://api.github.com/repos/{UNIST_RELEASE_REPOSITORY}/releases/tags/"
        f"{UNIST_RELEASE_TAG}"
    )


def _release_token() -> str | None:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token is None:
        return None
    token = token.strip()
    return token or None


def _github_headers(*, accept: str) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "zhuyin-workspace",
    }
    token = _release_token()
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _release_asset_url() -> str:
    """Resolve the named asset through GitHub's API for private releases."""

    direct_url = _release_url()
    if urlparse(direct_url).scheme != "https":
        return direct_url
    request = Request(
        _release_api_url(),
        headers=_github_headers(accept="application/vnd.github+json"),
    )
    try:
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError) as exc:
        token_hint = (
            " Set GH_TOKEN or GITHUB_TOKEN for this private release."
            if _release_token() is None
            else " Check that GH_TOKEN or GITHUB_TOKEN can read this repository."
        )
        raise RuntimeError(
            f"Unable to resolve UniST GitHub Release {UNIST_RELEASE_TAG!r}."
            f"{token_hint}"
        ) from exc
    if not isinstance(payload, Mapping) or payload.get("tag_name") != UNIST_RELEASE_TAG:
        raise RuntimeError("GitHub returned an unexpected UniST Release metadata response.")
    assets = payload.get("assets")
    if not isinstance(assets, list):
        raise RuntimeError("GitHub UniST Release metadata has no asset list.")
    for asset in assets:
        if not isinstance(asset, Mapping) or asset.get("name") != UNIST_RELEASE_ASSET:
            continue
        asset_url = asset.get("url")
        if not isinstance(asset_url, str) or not asset_url:
            raise RuntimeError("GitHub UniST Release asset has no download URL.")
        return asset_url
    raise RuntimeError(
        f"GitHub Release {UNIST_RELEASE_TAG!r} has no {UNIST_RELEASE_ASSET!r} asset."
    )


def _validate_asset_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("UniST distributed asset manifest must be a JSON object.")
    if payload.get("format_version") != _FORMAT_VERSION:
        raise ValueError("UniST distributed asset manifest has an unsupported format.")
    if payload.get("asset") != "unist-filter-selection":
        raise ValueError("UniST distributed asset manifest has an invalid asset type.")
    if payload.get("filter_revision") != UNIST_FILTER_REVISION:
        raise ValueError("UniST distributed asset manifest has an invalid filter revision.")
    return payload


def _download_release_asset(*, destination_root: Path, revision: str) -> None:
    """Download and atomically materialize the versioned GitHub Release archive."""

    archive_url = _release_asset_url()
    request = Request(
        archive_url,
        headers=_github_headers(accept="application/octet-stream"),
    )
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    archive_path: Path | None = None
    payload_path: Path | None = None
    staging = Path(tempfile.mkdtemp(prefix=".unist-release-", dir=destination_root.parent))
    try:
        with (
            urlopen(request, timeout=120) as response,
            tempfile.NamedTemporaryFile(
                dir=destination_root.parent,
                prefix=".unist-release-",
                suffix=".zip",
                delete=False,
            ) as output,
        ):
            archive_path = Path(output.name)
            shutil.copyfileobj(response, output)
        assert archive_path is not None
        with zipfile.ZipFile(archive_path) as bundle:
            members = bundle.infolist()
            payload_members = [
                member
                for member in members
                if not member.is_dir() and member.filename == _RELEASE_PAYLOAD
            ]
            if len(payload_members) != 1 or len(members) != 1:
                raise ValueError("UniST release bundle has an unexpected payload.")
            payload_path = staging / _RELEASE_PAYLOAD
            with bundle.open(payload_members[0]) as source, payload_path.open("wb") as output:
                shutil.copyfileobj(source, output)
        with tarfile.open(payload_path, mode="r:xz") as archive:
            for member in archive.getmembers():
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("UniST release archive contains an unsafe path.")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError("UniST release archive contains a non-regular file.")
                target = staging.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("UniST release archive contains an unreadable file.")
                with target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        staged_manifest = staging / _ASSET_MANIFEST_NAME
        try:
            payload = _validate_asset_payload(
                json.loads(staged_manifest.read_text(encoding="utf-8"))
            )
        except FileNotFoundError as exc:
            raise ValueError("UniST release archive has no top-level manifest.") from exc
        if payload.get("source_revision") != revision:
            raise ValueError("UniST release source revision does not match the loader.")
        _copy_file(staged_manifest, destination=destination_root / _ASSET_MANIFEST_NAME)
        splits = payload.get("splits")
        if not isinstance(splits, Mapping):
            raise ValueError("UniST release manifest has no split entries.")
        for split in splits:
            expected_manifest, expected_index = _asset_files(payload, split)
            for expected in (expected_manifest, expected_index):
                source = staging / Path(expected.path)
                if not source.is_file():
                    raise ValueError(f"UniST release archive is missing {expected.path!r}.")
                _validate_asset_file(source, expected)
                _copy_file(source, destination=destination_root / expected.path)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Unable to download UniST release asset {UNIST_RELEASE_ASSET!r}. "
            "Check network access, release permissions, or run the release prefetch "
            "on a connected machine."
        ) from exc
    finally:
        if archive_path is not None:
            archive_path.unlink(missing_ok=True)
        if payload_path is not None:
            payload_path.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)


def _read_asset_manifest() -> dict[str, Any]:
    path = _asset_manifest_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError("UniST distributed asset manifest is missing.") from exc
    return _validate_asset_payload(payload)


def _asset_files(payload: Mapping[str, Any], split: str) -> tuple[AssetFile, AssetFile]:
    splits = payload.get("splits")
    entry = splits.get(split) if isinstance(splits, Mapping) else None
    if not isinstance(entry, Mapping):
        raise ValueError(f"UniST distributed asset has no {split!r} split.")
    files: list[AssetFile] = []
    for name in ("manifest", "index"):
        item = entry.get(name)
        if not isinstance(item, Mapping):
            raise ValueError(f"UniST distributed asset has invalid {split!r} {name} metadata.")
        path, size, sha256 = item.get("path"), item.get("size"), item.get("sha256")
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or type(size) is not int
            or size < 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or not all(char in "0123456789abcdefABCDEF" for char in sha256)
        ):
            raise ValueError(f"UniST distributed asset has invalid {split!r} {name} metadata.")
        files.append(AssetFile(path, size, sha256))
    return files[0], files[1]


def _validate_asset_file(path: Path, expected: AssetFile) -> None:
    if not path.is_file() or path.stat().st_size != expected.size or _sha256(path) != expected.sha256:
        raise ValueError(f"UniST distributed asset failed integrity check: {path}.")


def ensure_published(*, split: str, revision: str) -> None:
    """Ensure one selection is present locally, downloading a verified copy if needed."""

    root = _root(split, revision)
    manifest_path = root / _MANIFEST_NAME
    index_path = root / _INDEX_NAME
    asset_manifest_path = _asset_manifest_path()
    local_complete = manifest_path.is_file() and index_path.is_file()
    if local_complete:
        # Existing materializations may predate the release loader and therefore
        # have no top-level manifest.  When one is present, use it to detect
        # partial writes or local corruption instead of trusting file presence.
        if not asset_manifest_path.is_file():
            return
        payload = _read_asset_manifest()
        if payload.get("source_revision") != revision:
            return
        expected_manifest, expected_index = _asset_files(payload, split)
        for expected in (expected_manifest, expected_index):
            target = datasets_home() / "unist" / UNIST_FILTER_REVISION / expected.path
            _validate_asset_file(target, expected)
        return
    _download_release_asset(
        destination_root=asset_manifest_path.parent,
        revision=revision,
    )
    payload = _read_asset_manifest()
    if payload.get("source_revision") != revision:
        raise ValueError("UniST distributed asset source revision does not match the loader.")
    expected_manifest, expected_index = _asset_files(payload, split)
    for expected in (expected_manifest, expected_index):
        target = datasets_home() / "unist" / UNIST_FILTER_REVISION / expected.path
        if not target.is_file():
            raise ValueError(f"UniST release did not materialize {expected.path!r}.")
        _validate_asset_file(target, expected)
    if expected_manifest.path != str(manifest_path.relative_to(datasets_home() / "unist" / UNIST_FILTER_REVISION)):
        raise ValueError("UniST distributed asset manifest path does not match the loader layout.")
    if expected_index.path != str(index_path.relative_to(datasets_home() / "unist" / UNIST_FILTER_REVISION)):
        raise ValueError("UniST distributed asset index path does not match the loader layout.")


def _dataset(*, split: str, revision: str, parsed: bool) -> Any:
    from .unist import _dataset as create_dataset

    return create_dataset(split=split, revision=revision, parsed=parsed)


def read_manifest(*, split: str, revision: str) -> PublishedManifest:
    ensure_published(split=split, revision=revision)
    return read_local_manifest(split=split, revision=revision)


def read_local_manifest(*, split: str, revision: str) -> PublishedManifest:
    """Read one local selection manifest without triggering a download."""

    path = _root(split, revision) / _MANIFEST_NAME
    return _parse_manifest(path, split=split, revision=revision)


def _parse_manifest(path: Path, *, split: str, revision: str) -> PublishedManifest:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"UniST published filter is missing for split={split!r}, revision={revision!r}. "
            "Run the UniST offline produce job before training."
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("UniST published filter manifest must be a JSON object.")
    expected = {
        "format_version": _FORMAT_VERSION,
        "filter_revision": UNIST_FILTER_REVISION,
        "split": split,
        "revision": revision,
        "index_dtype": "uint32-le",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"UniST published filter manifest has invalid {key}.")
    source_spec_id = payload.get("source_spec_id")
    total_count = payload.get("total_count")
    accepted_count = payload.get("accepted_count")
    if (
        not isinstance(source_spec_id, str)
        or not source_spec_id
        or type(total_count) is not int
        or total_count < 0
        or type(accepted_count) is not int
        or accepted_count < 0
        or accepted_count > total_count
    ):
        raise ValueError("UniST published filter manifest has invalid counts or source identity.")
    return PublishedManifest(split, revision, source_spec_id, total_count, accepted_count)


def open_published(*, split: str, revision: str) -> PublishedSelection:
    """Open a complete fixed selection without executing a filter predicate."""

    manifest = read_manifest(split=split, revision=revision)
    dataset = _dataset(split=split, revision=revision, parsed=True)
    if dataset.spec.id != manifest.source_spec_id:
        dataset.close()
        raise ValueError("UniST published filter source revision does not match the loader.")
    if len(dataset) != manifest.total_count:
        dataset.close()
        raise ValueError("UniST published filter source row count does not match the loader.")
    return PublishedSelection(dataset, _root(split, revision) / _INDEX_NAME, manifest.accepted_count)


def publish(*, split: str, revision: str) -> PublishedManifest:
    """Scan the raw length sidecar once and atomically publish accepted indexes."""

    dataset = _dataset(split=split, revision=revision, parsed=False)
    source = dataset.dataset
    column_names = getattr(source, "column_names", ())
    root = _root(split, revision)
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = root.parent / f".{split}.indices.{os.getpid()}.tmp"
    temporary_manifest = root.parent / f".{split}.manifest.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    temporary_manifest.unlink(missing_ok=True)
    accepted = 0
    total = len(source)
    try:
        with temporary.open("wb") as output:
            select_columns = getattr(source, "select_columns", None)
            selected_columns = _selection_columns(column_names)
            if callable(select_columns) and selected_columns is not None:
                selected = cast(Any, select_columns(selected_columns))
                offset = 0
                for batch in selected.iter(batch_size=1_000_000):
                    batch_size = len(batch[selected_columns[0]])
                    values = [
                        index
                        for index in range(offset, offset + batch_size)
                        if _batch_row_nonempty(batch, index - offset, selected_columns)
                    ]
                    if values:
                        if values[-1] > 0xFFFFFFFF:
                            raise ValueError("UniST source index exceeds uint32 range.")
                        output.write(struct.pack(f"<{len(values)}I", *values))
                        accepted += len(values)
                    offset += batch_size
                if offset != total:
                    raise ValueError("UniST source batch iteration changed its row count.")
            else:
                for index in range(total):
                    if all_fields_nonempty(source[index]):
                        output.write(struct.pack("<I", index))
                        accepted += 1
        manifest = PublishedManifest(split, revision, dataset.spec.id, total, accepted)
        root.mkdir(parents=True, exist_ok=True)
        temporary_manifest.write_text(
            json.dumps(manifest.as_dict(), ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, root / _INDEX_NAME)
        os.replace(temporary_manifest, root / _MANIFEST_NAME)
        return manifest
    finally:
        temporary.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
        dataset.close()


def build_asset_manifest(*, revision: str, splits: Iterable[str] = ("train", "validation")) -> dict[str, Any]:
    """Build the release manifest for already-produced local selections."""

    selected = tuple(splits)
    entries: dict[str, Any] = {}
    root = datasets_home() / "unist" / UNIST_FILTER_REVISION
    for split in selected:
        manifest_path = _root(split, revision) / _MANIFEST_NAME
        index_path = _root(split, revision) / _INDEX_NAME
        _parse_manifest(manifest_path, split=split, revision=revision)
        if not manifest_path.is_file() or not index_path.is_file():
            raise FileNotFoundError(f"UniST selection is missing for split={split!r}.")
        entries[split] = {
            "manifest": _asset_file(manifest_path, str(manifest_path.relative_to(root))).as_dict(),
            "index": _asset_file(index_path, str(index_path.relative_to(root))).as_dict(),
        }
    return {
        "format_version": _FORMAT_VERSION,
        "asset": "unist-filter-selection",
        "filter_revision": UNIST_FILTER_REVISION,
        "source_revision": revision,
        "splits": entries,
    }


def write_asset_manifest(*, revision: str, splits: Iterable[str] = ("train", "validation")) -> Path:
    """Write and return the top-level manifest used for release packaging."""

    path = _asset_manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                build_asset_manifest(revision=revision, splits=splits),
                ensure_ascii=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def package_asset(
    *,
    revision: str,
    output: Path,
    splits: Iterable[str] = ("train", "validation"),
) -> Path:
    """Package local selections for upload as a GitHub Release asset."""

    selected = tuple(splits)
    manifest_path = write_asset_manifest(revision=revision, splits=selected)
    root = manifest_path.parent
    manifest_payload = _read_asset_manifest()
    files = [manifest_path]
    for split in selected:
        expected_manifest, expected_index = _asset_files(manifest_payload, split)
        files.extend((root / expected_manifest.path, root / expected_index.path))
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    try:
        payload_path = temporary.with_suffix(".tar.xz")
        with tarfile.open(payload_path, mode="w:xz") as archive:
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(f"UniST release file is missing: {path}")
                archive.add(path, arcname=str(path.relative_to(root)))
        with zipfile.ZipFile(temporary, mode="w", compression=zipfile.ZIP_STORED) as bundle:
            bundle.write(payload_path, arcname=_RELEASE_PAYLOAD)
        payload_path.unlink(missing_ok=True)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
        payload_path = temporary.with_suffix(".tar.xz")
        payload_path.unlink(missing_ok=True)
    return output


def _selection_columns(column_names: Any) -> list[str] | None:
    names = set(column_names or ())
    columns: list[str] = []
    for field in _TOKEN_FIELDS:
        length_name = f"{field}_len"
        if field not in names:
            return None
        columns.append(length_name if length_name in names else field)
    columns.extend(_TEXT_AND_LANGUAGE_FIELDS)
    if not all(name in names for name in columns):
        return None
    return columns


def _batch_row_nonempty(
    batch: Mapping[str, Any],
    position: int,
    selected_columns: list[str],
) -> bool:
    for field, column in zip(
        _TOKEN_FIELDS,
        selected_columns[: len(_TOKEN_FIELDS)],
        strict=True,
    ):
        value = batch[column][position]
        if column == f"{field}_len":
            if value is None or value <= 0:
                return False
        elif not _nonempty(value):
            return False
    return all(
        _nonempty(batch[field][position]) for field in _TEXT_AND_LANGUAGE_FIELDS
    )


__all__ = [
    "PublishedManifest",
    "PublishedSelection",
    "UNIST_FILTER_REVISION",
    "UNIST_RELEASE_ASSET",
    "UNIST_RELEASE_REPOSITORY",
    "UNIST_RELEASE_TAG",
    "all_fields_nonempty",
    "build_asset_manifest",
    "ensure_published",
    "package_asset",
    "write_asset_manifest",
    "open_published",
    "publish",
    "read_local_manifest",
    "read_manifest",
]
