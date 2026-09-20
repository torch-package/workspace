from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from zhuyin import env
from zhuyin.virtual_disk import Ring, RingScratchClearedError, open_ring

_SLOT_BYTES = 1024 * 1024


@pytest.fixture
def homes(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    """Pin the local location to a permanent and a scratch home below ``tmp_path``."""

    static = tmp_path / "static"
    dynamic = tmp_path / "dynamic"
    with env.context(LOCATION="local", STATIC_HOME=static, DYNAMIC_HOME=dynamic):
        yield static, dynamic


def _roots(homes: tuple[Path, Path], family: str = "emilia") -> tuple[Path, Path]:
    static, dynamic = homes
    base = Path("anydataset") / "virtual_disk" / family
    return static / base, dynamic / base


def _producer(marker: str) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        payload = json.dumps({"marker": marker}).encode("utf-8")
        (path / "payload.json").write_bytes(payload)

    return write


def _assert_split(root: Path, scratch: Path) -> None:
    for slot_id in (0, 1):
        link = root / f"slot-{slot_id}"
        assert link.is_symlink(), f"{link} must stay a symlink across rotations"
        assert link.resolve() == (scratch / f"slot-{slot_id}").resolve()
    assert (root / "slot-2").is_dir()
    assert not (root / "slot-2").is_symlink()


def _assert_active_on_scratch(ring: Ring, root: Path, scratch: Path, marker: str) -> None:
    _assert_split(root, scratch)
    with ring.disk.acquire_active() as active:
        payload_path = active.path / "payload.json"
        assert json.loads(payload_path.read_text(encoding="utf-8")) == {"marker": marker}
        physical = payload_path.resolve()
        assert physical.is_relative_to(scratch.resolve())
        assert not physical.is_relative_to(root.resolve())
        slot = active.path.parent
    # The active slot is a symlink, so no payload directory really lives below
    # the permanent ring root.
    assert slot.is_symlink()
    assert not slot.resolve().is_relative_to(root.resolve())


def test_open_ring_puts_payload_slots_on_scratch(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)

    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)

    assert ring.family == "emilia"
    assert ring.root == root
    assert ring.scratch == scratch
    _assert_split(root, scratch)
    for slot_id in (0, 1):
        assert (scratch / f"slot-{slot_id}" / "data").is_dir()
    assert (root / "slot-2" / "data").is_dir()
    assert (root / "state.json").is_file()


def test_rotations_keep_payloads_on_scratch(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)
    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)

    ring.disk.stage_chunk("rev-1", _producer("rev-1"))
    ring.disk.rotate()
    _assert_active_on_scratch(ring, root, scratch, "rev-1")

    ring.disk.stage_chunk("rev-2", _producer("rev-2"))
    ring.disk.rotate()
    _assert_active_on_scratch(ring, root, scratch, "rev-2")


def test_real_directory_at_slot_path_is_refused(homes: tuple[Path, Path]) -> None:
    root, _ = _roots(homes)
    (root / "slot-0").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="symlink") as error:
        open_ring("emilia", slot_bytes=_SLOT_BYTES)

    message = str(error.value)
    assert str(root / "slot-0") in message
    assert "permanent" in message


def test_real_file_at_slot_path_is_refused(homes: tuple[Path, Path]) -> None:
    root, _ = _roots(homes)
    (root / "slot-1").parent.mkdir(parents=True)
    (root / "slot-1").write_bytes(b"not a slot")

    with pytest.raises(RuntimeError, match="symlink") as error:
        open_ring("emilia", slot_bytes=_SLOT_BYTES)

    assert "file" in str(error.value)


def test_symlink_to_wrong_target_is_refused(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)
    root.mkdir(parents=True)
    wrong = homes[0] / "elsewhere"
    wrong.mkdir(parents=True)
    (root / "slot-0").symlink_to(wrong, target_is_directory=True)

    with pytest.raises(RuntimeError, match="symlink") as error:
        open_ring("emilia", slot_bytes=_SLOT_BYTES)

    message = str(error.value)
    assert str(scratch / "slot-0") in message
    assert str(wrong) in message


@pytest.mark.parametrize(
    "family",
    ["", " ", ".", "..", "a/b", "a..b", ".hidden", "with space"],
)
def test_invalid_family_is_rejected(homes: tuple[Path, Path], family: str) -> None:
    with pytest.raises(ValueError, match="family"):
        open_ring(family, slot_bytes=_SLOT_BYTES)


@pytest.mark.parametrize("slot_bytes", [0, -1, True])
def test_slot_bytes_must_be_a_positive_integer(homes: tuple[Path, Path], slot_bytes: int) -> None:
    with pytest.raises(ValueError, match="slot_bytes"):
        open_ring("emilia", slot_bytes=slot_bytes)


def test_reopening_a_family_reuses_state_and_symlinks(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)
    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)
    ring.disk.stage_chunk("rev-1", _producer("rev-1"))
    ring.disk.rotate()

    reopened = open_ring("emilia", slot_bytes=_SLOT_BYTES)

    assert reopened.root == ring.root
    assert reopened.scratch == ring.scratch
    assert reopened.disk.status().active_chunk == "rev-1"
    _assert_active_on_scratch(reopened, root, scratch, "rev-1")


def test_open_ring_without_slot_bytes_uses_the_default(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)

    ring = open_ring("emilia")

    ring.disk.stage_chunk("rev-1", _producer("rev-1"))
    ring.disk.rotate()
    _assert_active_on_scratch(ring, root, scratch, "rev-1")


def test_cleared_active_scratch_is_detected(homes: tuple[Path, Path]) -> None:
    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)
    ring.disk.stage_chunk("rev-1", _producer("rev-1"))
    ring.disk.rotate()
    wiped = ring.disk.status().active_path
    shutil.rmtree(wiped)

    with pytest.raises(RingScratchClearedError) as error:
        open_ring("emilia", slot_bytes=_SLOT_BYTES)

    message = str(error.value)
    assert "emilia" in message
    assert "rev-1" in message
    assert str(wiped) in message


def test_cleared_ready_scratch_is_detected(homes: tuple[Path, Path]) -> None:
    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)
    ring.disk.stage_chunk("rev-1", _producer("rev-1"))
    assert ring.disk.status().prefetch_ready
    shutil.rmtree(ring.disk.status().prefetch_path)

    with pytest.raises(RingScratchClearedError, match="prefetch"):
        open_ring("emilia", slot_bytes=_SLOT_BYTES)


def test_empty_scratch_without_a_chunk_opens_cleanly(homes: tuple[Path, Path]) -> None:
    root, scratch = _roots(homes)
    open_ring("emilia", slot_bytes=_SLOT_BYTES)
    shutil.rmtree(scratch / "slot-0")
    shutil.rmtree(scratch / "slot-1")

    ring = open_ring("emilia", slot_bytes=_SLOT_BYTES)

    _assert_split(root, scratch)
    assert (scratch / "slot-0" / "data").is_dir()
    assert (scratch / "slot-1" / "data").is_dir()
    assert ring.disk.status().active_chunk is None
