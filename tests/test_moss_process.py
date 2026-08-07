from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from anydataset.types import AudioItem, AudioView, TextItem, TextView

from scripts.streaming_s2st.moss_process import (
    MOSS_RUNTIME_PROFILE,
    MossProcessError,
    MossRemoteError,
    MossTargetTTSProcess,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FAKE_MOSS = '''
from __future__ import annotations

import os
import time
from pathlib import Path

import torch


class _Output:
    def __init__(self, waveform, sample_rate):
        self.waveform = waveform
        self.sample_rate = sample_rate
        self.duration = waveform.shape[-1] / sample_rate


class MossTTS:
    def __init__(self):
        self.calls = 0

    @classmethod
    def from_pretrained(cls, model, **_kwargs):
        if _kwargs.get("revision", "missing") is not None:
            raise AssertionError("resolved MOSS snapshot must use revision=None")
        if _kwargs.get("local_files_only") is not True:
            raise AssertionError("resolved MOSS snapshot must be local-only")
        if _kwargs.get("trust_remote_code") is not True:
            raise AssertionError("MOSS remote code must be explicitly trusted")
        if _kwargs.get("runtime_kwargs") != {"max_new_tokens": 128}:
            raise AssertionError("MOSS runtime max_new_tokens must be pinned")
        if not Path(model).is_absolute() or not Path(model).is_dir():
            raise AssertionError("MOSS model must be a resolved local snapshot")
        codec_model = _kwargs.get("codec_model")
        if not isinstance(codec_model, str) or not Path(codec_model).is_dir():
            raise AssertionError("MOSS codec must be a resolved local snapshot")
        load_file = os.environ.get("MOSS_TEST_LOAD_FILE")
        if load_file is not None:
            with Path(load_file).open("a", encoding="utf-8") as stream:
                stream.write(f"{os.getpid()}\\n")
        if Path(model).name == "startup-error":
            raise RuntimeError("fake MOSS startup failed")
        return cls()

    def synthesize(self, texts, *, reference_audios):
        self.calls += 1
        if "truncate" in texts:
            reference = reference_audios[texts.index("truncate")]
            if reference.waveform.shape[-1] != 8 * reference.sample_rate:
                raise AssertionError("MOSS reference must be truncated to 8 seconds")
        if "raise" in texts:
            raise ValueError("fake MOSS synthesis failed")
        if "exit" in texts:
            os._exit(23)
        if "block" in texts:
            started_file = os.environ.get("MOSS_TEST_BLOCK_STARTED_FILE")
            if started_file is not None:
                Path(started_file).write_text(str(os.getpid()), encoding="utf-8")
            while True:
                time.sleep(1.0)
        return [
            _Output(
                torch.full((1, 4), float(self.calls + index)),
                24_000,
            )
            for index, _reference in enumerate(reference_audios)
        ]
'''

_FAKE_TTS = '''
class WaveformReference:
    def __init__(self, waveform, sample_rate):
        self.waveform = waveform
        self.sample_rate = sample_rate
'''


def test_persistent_worker_round_trips_batches_from_explicit_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_file = tmp_path / "loads.txt"
    _install_fake_runtime(tmp_path, monkeypatch)
    monkeypatch.setenv("MOSS_TEST_LOAD_FILE", str(load_file))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")

    with _proxy() as proxy:
        worker_pid = proxy.pid
        assert proxy.runtime_profile == MOSS_RUNTIME_PROFILE
        assert proxy.runtime_details == {
            "runtime_profile": MOSS_RUNTIME_PROFILE,
            "protocol_version": 1,
            "python_executable": str(Path(sys.executable).resolve()),
            "transformers_version": "5.0.0",
            "torch_version": torch.__version__,
            "cuda_visible_devices": "7",
            "device": "cpu",
        }
        first = proxy(
            [_text("first"), _text("second")],
            [_audio(1.0), _audio(2.0)],
        )
        second = proxy([_text("third")], [_audio(3.0)])

        assert proxy.pid == worker_pid
        assert [_waveform_value(item) for item in first] == [1.0, 2.0]
        assert [_waveform_value(item) for item in second] == [2.0]

    assert load_file.read_text(encoding="utf-8").splitlines() == [str(worker_pid)]
    assert not _process_active(worker_pid)


def test_remote_synthesis_error_is_structured_and_worker_stays_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch)

    with _proxy() as proxy:
        worker_pid = proxy.pid
        with pytest.raises(MossRemoteError) as caught:
            proxy([_text("raise")], [_audio(1.0)])

        error = caught.value
        assert error.phase == "synthesis"
        assert error.type_name == "ValueError"
        assert error.remote_message == "fake MOSS synthesis failed"
        assert "ValueError: fake MOSS synthesis failed" in error.remote_traceback
        assert proxy.pid == worker_pid
        assert _waveform_value(proxy([_text("recover")], [_audio(1.0)])[0]) == 2.0


def test_worker_truncates_reference_audio_before_moss_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch)
    sample_rate = 16_000
    reference = AudioItem(
        views={
            AudioView.WAVEFORM: (
                torch.ones((1, 10 * sample_rate)),
                sample_rate,
            )
        }
    )

    with _proxy() as proxy:
        output = proxy([_text("truncate")], [reference])

    assert _waveform_value(output[0]) == 1.0


def test_startup_error_is_structured_and_worker_is_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_file = tmp_path / "loads.txt"
    _install_fake_runtime(tmp_path, monkeypatch)
    monkeypatch.setenv("MOSS_TEST_LOAD_FILE", str(load_file))

    with pytest.raises(MossRemoteError) as caught:
        _proxy(model="startup-error")

    error = caught.value
    assert error.phase == "startup"
    assert error.type_name == "RuntimeError"
    assert error.remote_message == "fake MOSS startup failed"
    worker_pid = int(load_file.read_text(encoding="utf-8").strip())
    assert not _process_active(worker_pid)


def test_worker_rejects_wrong_transformers_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch, transformers_version="4.57.0")

    with pytest.raises(MossRemoteError) as caught:
        _proxy()

    error = caught.value
    assert error.phase == "startup"
    assert error.type_name == "RuntimeError"
    assert "requires transformers==5.0.0" in error.remote_message
    assert "found '4.57.0'" in error.remote_message


def test_close_is_idempotent_and_rejects_new_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch)
    proxy = _proxy()
    worker_pid = proxy.pid

    proxy.close()
    proxy.close()

    with pytest.raises(MossProcessError, match="closed"):
        proxy([_text("late")], [_audio(1.0)])
    assert not _process_active(worker_pid)


def test_transport_failure_aborts_and_reaps_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch)
    proxy = _proxy()
    worker_pid = proxy.pid

    with pytest.raises(MossProcessError, match="during synthesis"):
        proxy([_text("exit")], [_audio(1.0)])

    assert not _process_active(worker_pid)
    with pytest.raises(MossProcessError, match="closed"):
        proxy([_text("late")], [_audio(1.0)])


def test_worker_exits_when_parent_dies_during_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(tmp_path, monkeypatch)
    worker_pid_file = tmp_path / "worker-pid.txt"
    started_file = tmp_path / "started.txt"
    monkeypatch.setenv("MOSS_TEST_BLOCK_STARTED_FILE", str(started_file))
    helper_code = f'''
from pathlib import Path

import torch
from anydataset.types import AudioItem, AudioView, TextItem, TextView
from scripts.streaming_s2st.moss_process import MossTargetTTSProcess

proxy = MossTargetTTSProcess(
    python_executable={sys.executable!r},
    model="fake-model",
    revision="model-revision",
    codec_model="fake-codec",
    codec_revision="codec-revision",
    device="cpu",
    startup_timeout_seconds=10.0,
    shutdown_timeout_seconds=1.0,
    parent_check_interval_seconds=0.02,
)
Path({str(worker_pid_file)!r}).write_text(str(proxy.pid), encoding="utf-8")
proxy(
    [TextItem(views={{TextView.TEXT: "block"}})],
    [AudioItem(views={{AudioView.WAVEFORM: (torch.ones((1, 4)), 24_000)}})],
)
'''
    helper = subprocess.Popen(
        [sys.executable, "-c", helper_code],
        cwd=tmp_path,
        env=os.environ.copy(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker_pid: int | None = None
    try:
        _wait_for_file(worker_pid_file)
        worker_pid = int(worker_pid_file.read_text(encoding="utf-8"))
        _wait_for_file(started_file)
        assert int(started_file.read_text(encoding="utf-8")) == worker_pid

        helper.kill()
        helper.wait(timeout=5.0)

        _wait_for_process_exit(worker_pid)
    finally:
        if helper.poll() is None:
            helper.kill()
            helper.wait(timeout=5.0)
        if worker_pid is not None and _process_active(worker_pid):
            os.kill(worker_pid, signal.SIGKILL)


def test_rejects_invalid_timeout_before_starting_worker() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        _proxy(startup_timeout_seconds=float("nan"))
    with pytest.raises(TypeError, match="numeric"):
        _proxy(shutdown_timeout_seconds=None)  # type: ignore[arg-type]


def _proxy(
    *,
    model: str = "fake-model",
    startup_timeout_seconds: float | None = 10.0,
    shutdown_timeout_seconds: float = 2.0,
) -> MossTargetTTSProcess:
    return MossTargetTTSProcess(
        python_executable=sys.executable,
        model=model,
        revision="model-revision",
        codec_model="fake-codec",
        codec_revision="codec-revision",
        device="cpu",
        startup_timeout_seconds=startup_timeout_seconds,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        parent_check_interval_seconds=0.02,
    )


def _install_fake_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    transformers_version: str = "5.0.0",
) -> None:
    scripts = tmp_path / "scripts"
    package = scripts / "streaming_s2st"
    anytrain = tmp_path / "anytrain"
    tts = anytrain / "tts"
    package.mkdir(parents=True)
    tts.mkdir(parents=True)
    extension = (
        "from pkgutil import extend_path\n"
        "__path__ = extend_path(__path__, __name__)\n"
    )
    (scripts / "__init__.py").write_text(extension, encoding="utf-8")
    (package / "__init__.py").write_text(extension, encoding="utf-8")
    (package / "models.py").write_text(
        "raise RuntimeError('worker imported the full models module')\n",
        encoding="utf-8",
    )
    (anytrain / "__init__.py").write_text("", encoding="utf-8")
    (tts / "__init__.py").write_text(_FAKE_TTS, encoding="utf-8")
    (tts / "moss.py").write_text(_FAKE_MOSS, encoding="utf-8")
    (tmp_path / "transformers.py").write_text(
        f"__version__ = {transformers_version!r}\n",
        encoding="utf-8",
    )
    (tmp_path / "speech_to_speech.py").write_text(
        "raise RuntimeError('worker imported speech_to_speech')\n",
        encoding="utf-8",
    )
    (tmp_path / "lightning.py").write_text(
        "raise RuntimeError('worker imported lightning')\n",
        encoding="utf-8",
    )
    for name in ("fake-model", "fake-codec", "startup-error"):
        (tmp_path / name).mkdir()
    python_path = [
        entry
        for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if entry
    ]
    if str(_REPO_ROOT) not in python_path:
        python_path.append(str(_REPO_ROOT))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(python_path))
    monkeypatch.chdir(tmp_path)


def _text(value: str) -> TextItem:
    return TextItem(views={TextView.TEXT: value})


def _audio(value: float) -> AudioItem:
    return AudioItem(
        views={AudioView.WAVEFORM: (torch.full((1, 4), value), 24_000)}
    )


def _waveform_value(item: AudioItem) -> float:
    value = item.views[AudioView.WAVEFORM]
    assert isinstance(value, tuple)
    waveform, sample_rate = value
    assert isinstance(waveform, torch.Tensor)
    assert sample_rate == 24_000
    return float(waveform[0, 0])


def _wait_for_file(path: Path, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path}")


def _wait_for_process_exit(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_active(pid):
            return
        time.sleep(0.02)
    raise AssertionError(f"worker process {pid} did not exit")


def _process_active(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
