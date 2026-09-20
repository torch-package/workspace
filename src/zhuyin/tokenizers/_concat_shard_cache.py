"""LRU cache for torch-concatenated ``.pt`` feature shards.

Committed shards are immutable. The hot path therefore skips per-access whole-file
SHA256 and keeps multiple memory-mapped shard payloads so shuffled sample reads
do not reload a 60–100 MiB file on every shard switch.

True byte-offset mmap would need a raw/binary storage format; current
``torch.save`` shards only expose tensor-index offsets after load. ``mmap=True``
still lets the OS page the file instead of copying the whole payload eagerly.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from torch import Tensor


class ConcatShardCache:
    """Process-local LRU of loaded concatenated-shard tensors."""

    def __init__(self, *, capacity: int = 32) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer.")
        self.capacity = capacity
        self._entries: OrderedDict[Path, Mapping[str, Tensor]] = OrderedDict()

    def get(
        self,
        path: Path,
        *,
        expected_keys: frozenset[str],
        validate: Callable[[Mapping[str, Tensor]], None],
    ) -> Mapping[str, Tensor]:
        resolved = path.expanduser().resolve()
        cached = self._entries.get(resolved)
        if cached is not None:
            self._entries.move_to_end(resolved)
            return cached
        tensors = _load_shard_tensors(resolved, expected_keys=expected_keys)
        validate(tensors)
        self._entries[resolved] = tensors
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return tensors

    def clear(self) -> None:
        self._entries.clear()


def _load_shard_tensors(
    path: Path,
    *,
    expected_keys: frozenset[str],
) -> Mapping[str, Tensor]:
    try:
        loaded = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        # Older torch builds reject mmap=; fall back to a normal load.
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping) or frozenset(loaded) != expected_keys:
        raise ValueError(f"concatenated shard has an unsupported payload: {path}.")
    tensors = {key: value for key, value in loaded.items() if isinstance(value, Tensor)}
    if frozenset(tensors) != expected_keys:
        raise ValueError(f"concatenated shard entries must all be tensors: {path}.")
    return tensors
