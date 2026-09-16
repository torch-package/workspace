from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_audio_chunks import source_store

from scripts.anydataset_store.audio_chunks import plan, produce
from zhuyin.datasets.audio_chunks import Producer

WORKFLOW = Path(__file__).resolve().parents[1] / "scripts/anydataset_store/audio_chunks.py"


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    root = WORKFLOW.parents[3]
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(map(str, [root / "workspace/src", root / "third_party/anydataset/src"])),
    )


def test_reuses_process_and_identical_receipt(tmp_path: Path, runtime, capfd) -> None:
    source = source_store(tmp_path / "source")
    selections = tmp_path / "selections"
    for i in range(2):
        plan(source, selections / f"chunk-{i}.json", start=2 * i, rows=2)
    producer = Producer([sys.executable, str(WORKFLOW), "serve", "--selections", str(selections)])
    with producer:
        assert producer.pid is None
        producer("chunk-0", tmp_path / "first")
        pid = producer.pid
        producer("chunk-1", tmp_path / "second")
        assert producer.pid == pid
        producer.check()
        produce(selections / "chunk-1.json", tmp_path / "command")
        assert (tmp_path / "second/receipt.json").read_bytes() == (
            tmp_path / "command/receipt.json"
        ).read_bytes()
    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    logs = capfd.readouterr().err
    assert logs.count(f"pid={pid}") == 2
    assert "torch_threads=1" in logs
    producer.close()
    with pytest.raises(RuntimeError, match="closed"):
        producer("chunk-0", tmp_path / "again")


def test_production_error_never_publishes_receipt(tmp_path: Path, runtime) -> None:
    source = source_store(tmp_path / "source", wrong_duration=True)
    selections = tmp_path / "selections"
    plan(source, selections / "bad.json", start=0, rows=2)
    producer = Producer([sys.executable, str(WORKFLOW), "serve", "--selections", str(selections)])
    with pytest.raises(RuntimeError, match="duration mismatch"):
        producer("bad", tmp_path / "output")
    assert not (tmp_path / "output/receipt.json").exists()
    assert producer.pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(producer.pid, 0)


@pytest.mark.parametrize(
    "body,error",
    [
        ("import time; time.sleep(30)", TimeoutError),
        (
            "import os,struct,sys,time; os.write(int(sys.argv[-1]),struct.pack('!i',100)+b'{'); time.sleep(30)",
            TimeoutError,
        ),
        ("pass", (EOFError, ConnectionError)),
    ],
)
def test_timeout_and_eof_reap_worker(tmp_path: Path, body: str, error) -> None:
    producer = Producer([sys.executable, "-c", body], timeout_seconds=0.3)
    with pytest.raises(error):
        producer("chunk", tmp_path / "output")
    assert producer.pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(producer.pid, 0)


def test_close_interrupts_inflight_and_rejects_concurrent_request(tmp_path: Path) -> None:
    producer = Producer([sys.executable, "-c", "import time; time.sleep(30)"], timeout_seconds=30)
    errors = []

    def request():
        try:
            producer("chunk", tmp_path / "output")
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=request)
    thread.start()
    deadline = time.monotonic() + 5
    while producer.pid is None and time.monotonic() < deadline:
        time.sleep(0.01)
    with pytest.raises(RuntimeError, match="one in-flight"):
        producer("other", tmp_path / "other")
    started = time.monotonic()
    producer.close()
    thread.join(timeout=5)
    assert not thread.is_alive() and len(errors) == 1
    assert time.monotonic() - started < 6


def test_parent_pipe_eof_stops_worker_even_during_request(tmp_path: Path, runtime) -> None:
    # A FIFO blocks selection loading; closing the unique parent lifeline must
    # stop the worker without waiting for the pending source read.
    import json
    import socket
    from multiprocessing.connection import Connection

    os.mkfifo(tmp_path / "chunk.json")
    local, child = socket.socketpair()
    worker = subprocess.Popen(
        [
            sys.executable,
            str(WORKFLOW),
            "serve",
            "--selections",
            str(tmp_path),
            "--connection-fd",
            str(child.fileno()),
        ],
        pass_fds=(child.fileno(),),
        stdin=subprocess.PIPE,
    )
    child.close()
    channel = Connection(local.detach())
    try:
        channel.send_bytes(
            json.dumps({"chunk_id": "chunk", "output_dir": str(tmp_path / "output")}).encode()
        )
        assert worker.stdin is not None
        worker.stdin.close()
        assert worker.wait(timeout=15) != 0
        assert not (tmp_path / "output/receipt.json").exists()
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        channel.close()
