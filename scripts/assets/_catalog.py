"""Observer namespace, probe contracts, and materialized-asset adaptation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

from anydataset.store import MaterializationStatus

from zhuyin.assets import RegisteredMaterializedAsset

Resolver = Callable[[str], dict[str, object]]
Loader = Callable[[str], object]
Inspector = Callable[[object], dict[str, object]]
Sampler = Callable[[object, int], object]
Selection = Mapping[str, str]
ViewDescriber = Callable[[Selection], dict[str, object]]
Previewer = Callable[[Selection], dict[str, object]]


@dataclass(frozen=True)
class AssetBrowser:
    """Independent lazy browser owned by one logical asset entrance."""

    describe: ViewDescriber
    preview: Previewer


@dataclass(frozen=True)
class AssetProbe:
    """Operations needed to observe one logical asset."""

    entry: str
    resolve: Resolver
    load: Loader
    inspect: Inspector
    sample: Sampler | None
    browser: AssetBrowser | None = None


@dataclass(frozen=True)
class RegisteredAsset:
    """One observer leaf, identified by its canonical namespace path."""

    path: tuple[str, ...]
    probe: AssetProbe

    @property
    def name(self) -> str:
        """Return the slash-delimited asset ID used by the CLI and reports."""

        return _render_path(self.path)


class AssetNode:
    """One logical asset node which may also own derived-view children."""

    def __init__(self, path: tuple[str, ...] = ()) -> None:
        self.path = path
        self.children: dict[str, AssetNode] = {}
        self.probe: AssetProbe | None = None

    def group(self, segment: str) -> AssetNode:
        """Return or create a namespace child."""

        segment = _asset_segment(segment)
        child = self.children.get(segment)
        if child is None:
            child = AssetNode((*self.path, segment))
            self.children[segment] = child
        return child

    def define(self, probe: AssetProbe) -> AssetProbe:
        """Bind a probe to this node without preventing derived children."""

        if not isinstance(probe, AssetProbe):
            raise TypeError(f"asset node must use AssetProbe, got {type(probe).__name__}.")
        if self.probe is not None:
            raise ValueError(f"duplicate asset path {_render_path(self.path)!r}.")
        self.probe = probe
        return probe

    def asset(self, segment: str, probe: AssetProbe) -> AssetProbe:
        """Register one executable leaf below this namespace node."""

        segment = _asset_segment(segment)
        if not isinstance(probe, AssetProbe):
            raise TypeError(f"asset leaf must use AssetProbe, got {type(probe).__name__}.")
        path = (*self.path, segment)
        child = self.children.get(segment)
        if child is None:
            child = AssetNode(path)
            self.children[segment] = child
        return child.define(probe)

    def assets(self) -> Iterable[RegisteredAsset]:
        """Yield defined assets in stable depth-first insertion order."""

        if self.probe is not None:
            yield RegisteredAsset(self.path, self.probe)
        for child in self.children.values():
            yield from child.assets()


class ObserverCatalog:
    """Register observer probes in a namespace tree and flatten them in DFS order."""

    def __init__(self) -> None:
        self._root = AssetNode()

    def group(self, *segments: str) -> AssetNode:
        """Return or create a namespace path for hierarchical registration."""

        if not segments:
            raise ValueError("asset namespace must contain at least one segment.")
        node = self._root
        for segment in segments:
            node = node.group(segment)
        return node

    def assets(self) -> tuple[RegisteredAsset, ...]:
        """Return all defined assets in stable depth-first insertion order."""

        return tuple(self._root.assets())

    def select(self, paths: str | Sequence[str] | None = None) -> tuple[RegisteredAsset, ...]:
        """Select leaf or namespace paths while preserving global DFS order."""

        if paths is None:
            return self.assets()
        values = (paths,) if isinstance(paths, str) else tuple(paths)
        selected = tuple(dict.fromkeys(_asset_path(value) for value in values))
        for path in selected:
            if self._find(path) is None:
                raise ValueError(f"unknown asset path {_render_path(path)!r}.")
        return tuple(
            leaf
            for leaf in self.assets()
            if any(leaf.path[: len(path)] == path for path in selected)
        )

    def get(self, path: str | Sequence[str]) -> RegisteredAsset:
        """Return the one executable asset at an exact namespace path."""

        resolved = _asset_path(path)
        node = self._find(resolved)
        if node is None:
            raise ValueError(f"unknown asset path {_render_path(resolved)!r}.")
        if node.probe is None:
            raise ValueError(f"asset path {_render_path(resolved)!r} is a namespace, not an asset.")
        return RegisteredAsset(resolved, node.probe)

    def _find(self, path: Sequence[str]) -> AssetNode | None:
        node = self._root
        for segment in path:
            node = node.children.get(segment)
            if node is None:
                return None
        return node


@dataclass(frozen=True)
class MaterializationObservation:
    """Observer-owned report state derived from an AnyDataset status."""

    output_dir: Path
    state: str
    completed_samples: int
    expected_samples: int | None
    sealed: bool

    @classmethod
    def from_status(cls, status: MaterializationStatus) -> MaterializationObservation:
        """Convert durable status to the Observatory schema-v1 state names."""

        if status.sealed:
            state = "completed"
        elif status.completed_samples > 0:
            state = "generating"
        else:
            state = "empty"
        return cls(
            output_dir=status.output_dir,
            state=state,
            completed_samples=status.completed_samples,
            expected_samples=status.expected_samples,
            sealed=status.sealed,
        )


def _materialized_probe(registered: RegisteredMaterializedAsset) -> AssetProbe:
    return AssetProbe(
        entry=f"{registered.entry}(...).load()",
        resolve=partial(_resolve_materialized, registered=registered),
        load=partial(_load_materialized, registered=registered),
        inspect=_inspect_dataset,
        sample=_sample_dataset,
    )


def _resolve_materialized(
    split: str,
    *,
    registered: RegisteredMaterializedAsset,
) -> dict[str, object]:
    del split
    resource = registered.build()
    status = resource.status()
    if not isinstance(status, MaterializationStatus):
        raise TypeError(
            f"registered asset {registered.entry} status() must return MaterializationStatus."
        )
    observation = MaterializationObservation.from_status(status)
    result: dict[str, object] = {
        "kind": "dataset",
        "family": registered.family,
        "parameters": dict(registered.parameters),
        "state": observation.state,
        "completed_samples": observation.completed_samples,
        "expected_samples": observation.expected_samples,
        "sealed": observation.sealed,
        **_path_info(observation.output_dir),
    }
    qwen_lineage = getattr(resource, "resolved_qwen_lineage", None)
    if qwen_lineage is not None:
        if not isinstance(qwen_lineage, str) or not qwen_lineage:
            raise ValueError("materialized Qwen lineage must be a non-empty string.")
        result["qwen_lineage"] = qwen_lineage
    return result


def _load_materialized(
    split: str,
    *,
    registered: RegisteredMaterializedAsset,
) -> object:
    del split
    return registered.build().load()


def _materialized_leaf(registered: RegisteredMaterializedAsset) -> str:
    return ",".join(
        f"{_asset_parameter(name)}={_asset_parameter(value)}"
        for name, value in registered.parameters
    )


def _asset_parameter(value: object) -> str:
    rendered = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return "".join(
        character
        if character.isascii() and (character.isalnum() or character in "-_")
        else f"%{ord(character):02X}"
        for character in rendered.strip('"')
    )


def _inspect_dataset(dataset: object) -> dict[str, object]:
    count = len(cast(Sequence[object], dataset))
    return {"sample_count": count, "empty": count == 0}


def _sample_dataset(dataset: object, sample_index: int) -> object:
    return cast(Sequence[object], dataset)[sample_index]


@contextmanager
def opened[T](resource: T) -> Iterator[T]:
    """Close an opened resource on success and failure without replacing its error."""

    try:
        yield resource
    except BaseException as error:
        try:
            _close(resource)
        except Exception as close_error:
            error.add_note(
                f"closing {type(resource).__name__} also failed: "
                f"{type(close_error).__name__}: {close_error}"
            )
        raise
    else:
        _close(resource)


def _close(resource: object) -> None:
    close = getattr(resource, "close", None)
    if close is None:
        return
    if not callable(close):
        raise TypeError(f"{type(resource).__name__}.close must be callable.")
    close()


def _path_info(path: Path) -> dict[str, object]:
    result: dict[str, object] = {"path": str(path)}
    try:
        if path.is_dir():
            result["path_type"] = "directory"
        elif path.is_file():
            result["path_type"] = "file"
        elif path.exists():
            result["path_type"] = "other"
        else:
            result["path_type"] = "missing"
    except OSError as error:
        result["path_type"] = "error"
        result["path_error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    return result


def _classify_resolved_path(result: dict[str, object]) -> None:
    path_type = result.get("path_type")
    if path_type == "missing":
        path = result.get("path")
        result["status"] = "missing"
        result["error"] = {
            "type": "FileNotFoundError",
            "message": f"resolved asset path does not exist: {path}",
        }
    elif path_type == "error":
        result["status"] = "error"
        result["error"] = result["path_error"]
    elif path_type != "directory":
        path = result.get("path")
        result["status"] = "error"
        result["error"] = {
            "type": "NotADirectoryError",
            "message": f"resolved asset path is not a directory: {path}",
        }


def _asset_segment(segment: str) -> str:
    if (
        not isinstance(segment, str)
        or not segment
        or segment.strip() != segment
        or "/" in segment
        or "." in segment
    ):
        raise ValueError(f"invalid asset namespace segment: {segment!r}.")
    return segment


def _asset_path(path: str | Sequence[str]) -> tuple[str, ...]:
    segments = tuple(path.split("/")) if isinstance(path, str) else tuple(path)
    if not segments:
        raise ValueError("asset path must contain at least one namespace segment.")
    return tuple(_asset_segment(segment) for segment in segments)


def _render_path(path: Sequence[str]) -> str:
    return "/".join(path)
