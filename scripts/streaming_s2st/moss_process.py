"""Persistent MOSS-TTS worker isolated behind a local pipe RPC.

The producer process can keep its Qwen/Transformers runtime while this module
starts MOSS with a different, explicitly selected Python executable.  Only
trusted local objects cross the inherited ``multiprocessing.Connection``; no
RPC traffic is written to stdout or stderr.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from anydataset.types import AudioItem, TextItem

_MODULE = "scripts.streaming_s2st.moss_process"
_PROTOCOL_VERSION = 1
_TRANSFORMERS_VERSION = "5.0.0"
_PARENT_GONE_EXIT_CODE = 70
_POLL_SECONDS = 0.1
MOSS_RUNTIME_PROFILE = "moss-process-rpc-v1-transformers-5.0.0"


class MossProcessError(RuntimeError):
    """A MOSS worker lifecycle or RPC transport failure."""


class MossRemoteError(MossProcessError):
    """A structured exception raised by the isolated MOSS worker."""

    def __init__(
        self,
        *,
        phase: str,
        type_name: str,
        message: str,
        remote_traceback: str,
    ) -> None:
        self.phase = phase
        self.type_name = type_name
        self.remote_message = message
        self.remote_traceback = remote_traceback
        super().__init__(
            f"MOSS worker {phase} failed with {type_name}: {message}\n"
            f"{remote_traceback}"
        )


class _MossTargetTTS:
    """Dependency-light MOSS adapter loaded only inside the TF5 worker."""

    def __init__(
        self,
        *,
        model: str | Path,
        revision: str,
        codec_model: str | Path,
        codec_revision: str,
        device: str,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        max_new_tokens: int = 128,
        reference_seconds: float = 8.0,
        runtime_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        import torch
        from anytrain.tts.moss import MossTTS

        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("MOSS target TTS max_new_tokens must be positive.")
        self.reference_seconds = _positive_float(
            reference_seconds,
            "MOSS reference_seconds",
        )
        if dtype != "bfloat16":
            raise ValueError("MOSS worker dtype must be 'bfloat16'.")
        load_options: dict[str, object] = {"dtype": torch.bfloat16}
        if attn_implementation is not None:
            load_options["attn_implementation"] = attn_implementation
        runtime = dict(runtime_kwargs or {})
        runtime["max_new_tokens"] = max_new_tokens
        loader = cast(Any, MossTTS.from_pretrained)
        loader_revision = _non_empty_string(revision, "MOSS model revision")
        self.tts = loader(
            _snapshot_source(model, loader_revision),
            # Both repositories are already pinned to local snapshots.  The
            # TF5 remote processor forwards a non-None revision to its model
            # constructor, where it is not a supported argument.
            revision=None,
            codec_model=_snapshot_source(
                codec_model,
                _non_empty_string(codec_revision, "MOSS codec revision"),
            ),
            device=device,
            local_files_only=True,
            trust_remote_code=True,
            runtime_kwargs=runtime,
            **load_options,
        )

    def __call__(
        self,
        texts: Sequence[str],
        references: Sequence[tuple[Any, int]],
    ) -> Sequence[object]:
        from anytrain.tts import WaveformReference

        if len(texts) != len(references):
            raise ValueError("target TTS reference count must match the text batch.")
        audio_references = []
        for waveform, sample_rate in references:
            frames = max(1, int(self.reference_seconds * sample_rate))
            audio_references.append(
                WaveformReference(waveform[..., :frames], sample_rate)
            )
        outputs = self.tts.synthesize(
            list(texts),
            reference_audios=audio_references,
        )
        if not isinstance(outputs, Sequence):
            raise TypeError("MOSS target TTS must return a sequence.")
        return outputs


class MossTargetTTSProcess:
    """Persistent proxy for ``MossTargetTTS`` in an isolated Python runtime."""

    def __init__(
        self,
        *,
        python_executable: str | Path,
        model: str | Path,
        revision: str,
        codec_model: str | Path,
        codec_revision: str,
        device: str,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        max_new_tokens: int = 128,
        reference_seconds: float = 8.0,
        runtime_kwargs: Mapping[str, object] | None = None,
        startup_timeout_seconds: float | None = 1_800.0,
        request_timeout_seconds: float | None = None,
        shutdown_timeout_seconds: float = 10.0,
        parent_check_interval_seconds: float = 0.1,
    ) -> None:
        self.python_executable = _python_executable(
            python_executable,
            "MOSS worker Python executable",
        )
        self._canonical_python_executable = str(
            Path(self.python_executable).resolve()
        )
        self.startup_timeout_seconds = _optional_positive_float(
            startup_timeout_seconds,
            "MOSS worker startup_timeout_seconds",
        )
        self.request_timeout_seconds = _optional_positive_float(
            request_timeout_seconds,
            "MOSS worker request_timeout_seconds",
        )
        self.shutdown_timeout_seconds = _positive_float(
            shutdown_timeout_seconds,
            "MOSS worker shutdown_timeout_seconds",
        )
        self.parent_check_interval_seconds = _positive_float(
            parent_check_interval_seconds,
            "MOSS worker parent_check_interval_seconds",
        )
        self._config: dict[str, object] = {
            "model": str(model),
            "revision": revision,
            "codec_model": str(codec_model),
            "codec_revision": codec_revision,
            "device": device,
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "max_new_tokens": max_new_tokens,
            "reference_seconds": reference_seconds,
            "runtime_kwargs": None
            if runtime_kwargs is None
            else dict(runtime_kwargs),
        }
        self._connection: Connection | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._runtime_details: dict[str, object] | None = None
        self._closed = False
        self._next_request_id = 1
        self._lock = threading.Lock()
        self._start()

    @property
    def pid(self) -> int:
        """Return the live worker PID."""

        process = self._process
        if process is None or process.poll() is not None:
            raise MossProcessError("MOSS worker is not running.")
        return process.pid

    @property
    def runtime_profile(self) -> str:
        """Return the verified stable worker runtime identity."""

        return MOSS_RUNTIME_PROFILE

    @property
    def runtime_details(self) -> Mapping[str, object]:
        """Return verified diagnostic details reported by the worker."""

        details = self._runtime_details
        if details is None:
            raise MossProcessError("MOSS worker runtime has not been verified.")
        return dict(details)

    def __call__(
        self,
        texts: Sequence[TextItem],
        references: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        if len(texts) != len(references):
            raise ValueError("target TTS reference count must match the text batch.")
        with self._lock:
            self._require_open()
            response = self._exchange(
                {
                    "command": "synthesize",
                    "texts": _encode_text_batch(texts),
                    "references": _encode_audio_batch(references),
                },
                timeout=self.request_timeout_seconds,
                phase="synthesis",
            )
            value = response.get("value")
            if not isinstance(value, (list, tuple)):
                self._abort()
                raise MossProcessError(
                    "MOSS worker returned a non-sequence synthesis result."
                )
            if len(value) != len(texts):
                self._abort()
                raise MossProcessError(
                    "MOSS worker synthesis output count does not match the input batch."
                )
            return _decode_audio_batch(value)

    def close(self) -> None:
        """Close the RPC connection and reap the persistent worker."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            connection = self._connection
            process = self._process
            if connection is not None and process is not None and process.poll() is None:
                try:
                    response = self._exchange(
                        {"command": "close"},
                        timeout=self.shutdown_timeout_seconds,
                        phase="shutdown",
                        require_open=False,
                    )
                    if response.get("status") != "closed":
                        raise MossProcessError(
                            "MOSS worker returned an invalid shutdown response."
                        )
                except (MossProcessError, OSError, EOFError, TimeoutError):
                    pass
            self._close_connection()
            self._reap_process()

    def __enter__(self) -> MossTargetTTSProcess:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _start(self) -> None:
        parent_connection, worker_connection = Pipe(duplex=True)
        command = [
            self.python_executable,
            "-m",
            _MODULE,
            "--worker",
            "--connection-fd",
            str(worker_connection.fileno()),
            "--parent-pid",
            str(os.getpid()),
            "--parent-check-interval-seconds",
            str(self.parent_check_interval_seconds),
        ]
        try:
            process = subprocess.Popen(
                command,
                close_fds=True,
                pass_fds=(worker_connection.fileno(),),
                stdin=subprocess.DEVNULL,
                env=_worker_environment(),
            )
        except Exception:
            parent_connection.close()
            worker_connection.close()
            raise
        worker_connection.close()
        self._connection = cast(Connection, parent_connection)
        self._process = process
        try:
            response = self._exchange(
                {"command": "initialize", "config": self._config},
                request_id=0,
                timeout=self.startup_timeout_seconds,
                phase="startup",
            )
            if response.get("status") != "ready":
                raise MossProcessError("MOSS worker returned an invalid ready response.")
            worker_pid = response.get("worker_pid")
            if worker_pid != process.pid:
                raise MossProcessError("MOSS worker ready response has an invalid PID.")
            if response.get("runtime_profile") != MOSS_RUNTIME_PROFILE:
                raise MossProcessError(
                    "MOSS worker ready response has an invalid runtime profile."
                )
            if response.get("transformers_version") != _TRANSFORMERS_VERSION:
                raise MossProcessError(
                    "MOSS worker ready response has an invalid Transformers version."
                )
            self._runtime_details = _validate_runtime_details(
                response.get("runtime_details"),
                python_executable=self._canonical_python_executable,
                device=self._config["device"],
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        except Exception:
            self._closed = True
            self._abort()
            raise

    def _exchange(
        self,
        payload: Mapping[str, object],
        *,
        timeout: float | None,
        phase: str,
        request_id: int | None = None,
        require_open: bool = True,
    ) -> dict[str, object]:
        if require_open:
            self._require_open()
        connection = self._connection
        if connection is None:
            raise MossProcessError("MOSS worker connection is closed.")
        current_id = self._next_request_id if request_id is None else request_id
        if request_id is None:
            self._next_request_id += 1
        request = {
            "protocol_version": _PROTOCOL_VERSION,
            "request_id": current_id,
            **payload,
        }
        try:
            connection.send(request)
            response = self._receive(timeout=timeout, phase=phase)
        except TimeoutError:
            self._abort()
            raise
        except MossProcessError:
            self._abort()
            raise
        except (BrokenPipeError, ConnectionError, EOFError, OSError) as error:
            self._abort()
            raise MossProcessError(
                f"MOSS worker connection failed during {phase}: {error}"
            ) from error
        if response.get("protocol_version") != _PROTOCOL_VERSION:
            self._abort()
            raise MossProcessError("MOSS worker returned an incompatible protocol version.")
        if response.get("request_id") != current_id:
            self._abort()
            raise MossProcessError("MOSS worker returned an unexpected request ID.")
        status = response.get("status")
        if status == "error":
            try:
                remote_error = _remote_error(response, default_phase=phase)
            except MossProcessError:
                self._abort()
                raise
            raise remote_error
        if not isinstance(status, str):
            self._abort()
            raise MossProcessError("MOSS worker returned an invalid response status.")
        return response

    def _receive(self, *, timeout: float | None, phase: str) -> dict[str, object]:
        connection = self._connection
        process = self._process
        if connection is None or process is None:
            raise MossProcessError("MOSS worker has not been started.")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"MOSS worker timed out during {phase}.")
            wait = _POLL_SECONDS if remaining is None else min(_POLL_SECONDS, remaining)
            if connection.poll(wait):
                value = connection.recv()
                if not isinstance(value, dict):
                    raise MossProcessError("MOSS worker returned a malformed response.")
                return cast(dict[str, object], value)
            exit_code = process.poll()
            if exit_code is not None:
                raise MossProcessError(
                    f"MOSS worker exited during {phase} with code {exit_code}."
                )

    def _require_open(self) -> None:
        if self._closed:
            raise MossProcessError("MOSS worker is closed.")
        process = self._process
        if process is None or process.poll() is not None:
            raise MossProcessError("MOSS worker is not running.")

    def _abort(self) -> None:
        self._closed = True
        self._close_connection()
        self._reap_process()

    def _close_connection(self) -> None:
        connection = self._connection
        self._connection = None
        if connection is not None:
            connection.close()

    def _reap_process(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            process.wait(timeout=self.shutdown_timeout_seconds)
            return
        except subprocess.TimeoutExpired:
            process.terminate()
        try:
            process.wait(timeout=self.shutdown_timeout_seconds)
            return
        except subprocess.TimeoutExpired:
            process.kill()
        process.wait(timeout=self.shutdown_timeout_seconds)


def _worker_environment() -> dict[str, str]:
    environment = os.environ.copy()
    root = str(Path(__file__).resolve().parents[2])
    entries = [
        entry
        for entry in environment.get("PYTHONPATH", "").split(os.pathsep)
        if entry
    ]
    if root not in entries:
        entries.append(root)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    return environment


def _remote_error(
    response: Mapping[str, object],
    *,
    default_phase: str,
) -> MossRemoteError:
    error = response.get("error")
    if not isinstance(error, dict):
        raise MossProcessError("MOSS worker returned a malformed error response.")
    phase = error.get("phase", default_phase)
    type_name = error.get("type_name")
    message = error.get("message")
    remote_traceback = error.get("traceback")
    if not all(
        isinstance(value, str)
        for value in (phase, type_name, message, remote_traceback)
    ):
        raise MossProcessError("MOSS worker returned malformed error details.")
    return MossRemoteError(
        phase=cast(str, phase),
        type_name=cast(str, type_name),
        message=cast(str, message),
        remote_traceback=cast(str, remote_traceback),
    )


def _serve(connection_fd: int, parent_pid: int, check_interval: float) -> None:
    connection = Connection(connection_fd)
    _arm_parent_death(parent_pid, check_interval)
    try:
        request = connection.recv()
    except EOFError:
        connection.close()
        return
    request_id = _request_id(request)
    try:
        config = _initialize_config(request)
        runtime_details = _worker_runtime_details(config)
        target_tts = _load_target_tts(config)
    except Exception as error:
        _send_error(connection, request_id, "startup", error)
        connection.close()
        return
    if not _send(
        connection,
        {
            "protocol_version": _PROTOCOL_VERSION,
            "request_id": request_id,
            "status": "ready",
            "worker_pid": os.getpid(),
            "runtime_profile": MOSS_RUNTIME_PROFILE,
            "transformers_version": runtime_details["transformers_version"],
            "runtime_details": runtime_details,
        },
    ):
        connection.close()
        return

    while True:
        try:
            request = connection.recv()
        except EOFError:
            break
        request_id = _request_id(request)
        try:
            command = _command(request)
            if command == "close":
                _send(
                    connection,
                    {
                        "protocol_version": _PROTOCOL_VERSION,
                        "request_id": request_id,
                        "status": "closed",
                    },
                )
                break
            if command != "synthesize":
                raise ValueError(f"unsupported MOSS worker command: {command!r}.")
            text_payloads, reference_payloads = _batch(request)
            texts = _decode_text_values(text_payloads)
            references = _decode_waveform_batch(reference_payloads)
            outputs = target_tts(texts, references)
            if not isinstance(outputs, Sequence):
                raise TypeError("MOSS target TTS must return a sequence.")
            values = list(outputs)
            if len(values) != len(texts):
                raise ValueError(
                    "MOSS target TTS output count must match the input batch."
                )
            if not _send_value(
                connection,
                request_id,
                _encode_tts_outputs(values),
            ):
                break
        except Exception as error:
            if not _send_error(connection, request_id, "synthesis", error):
                break
    connection.close()


def _load_target_tts(config: Mapping[str, object]) -> Any:
    loader = cast(Any, _MossTargetTTS)
    return loader(**dict(config))


def _worker_runtime_details(config: Mapping[str, object]) -> dict[str, object]:
    import torch
    import transformers

    version = getattr(transformers, "__version__", None)
    if version != _TRANSFORMERS_VERSION:
        raise RuntimeError(
            "MOSS worker requires transformers=="
            f"{_TRANSFORMERS_VERSION}, found {version!r}."
        )
    device = config.get("device")
    if not isinstance(device, str) or not device:
        raise ValueError("MOSS worker device must be a non-empty string.")
    return {
        "runtime_profile": MOSS_RUNTIME_PROFILE,
        "protocol_version": _PROTOCOL_VERSION,
        "python_executable": str(Path(sys.executable).resolve()),
        "transformers_version": version,
        "torch_version": str(torch.__version__),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": device,
    }


def _validate_runtime_details(
    value: object,
    *,
    python_executable: str,
    device: object,
    cuda_visible_devices: str | None,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise MossProcessError("MOSS worker returned malformed runtime details.")
    expected = {
        "runtime_profile": MOSS_RUNTIME_PROFILE,
        "protocol_version": _PROTOCOL_VERSION,
        "python_executable": python_executable,
        "transformers_version": _TRANSFORMERS_VERSION,
        "cuda_visible_devices": cuda_visible_devices,
        "device": device,
    }
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            raise MossProcessError(
                f"MOSS worker runtime detail {name!r} does not match the request."
            )
    torch_version = value.get("torch_version")
    if not isinstance(torch_version, str) or not torch_version:
        raise MossProcessError(
            "MOSS worker runtime detail 'torch_version' must be non-empty."
        )
    return cast(dict[str, object], value)


def _initialize_config(request: object) -> dict[str, object]:
    if not isinstance(request, dict):
        raise TypeError("MOSS worker initialization request must be a mapping.")
    if request.get("protocol_version") != _PROTOCOL_VERSION:
        raise ValueError("incompatible MOSS worker protocol version.")
    if request.get("command") != "initialize":
        raise ValueError("the first MOSS worker command must be initialize.")
    config = request.get("config")
    if not isinstance(config, dict):
        raise TypeError("MOSS worker config must be a mapping.")
    return cast(dict[str, object], config)


def _command(request: object) -> str:
    if not isinstance(request, dict):
        raise TypeError("MOSS worker request must be a mapping.")
    if request.get("protocol_version") != _PROTOCOL_VERSION:
        raise ValueError("incompatible MOSS worker protocol version.")
    command = request.get("command")
    if not isinstance(command, str):
        raise TypeError("MOSS worker command must be a string.")
    return command


def _request_id(request: object) -> int:
    if not isinstance(request, dict):
        return -1
    request_id = request.get("request_id")
    return request_id if type(request_id) is int else -1


def _batch(request: Mapping[str, object]) -> tuple[list[object], list[object]]:
    texts = request.get("texts")
    references = request.get("references")
    if not isinstance(texts, (list, tuple)):
        raise TypeError("MOSS worker texts must be a sequence.")
    if not isinstance(references, (list, tuple)):
        raise TypeError("MOSS worker references must be a sequence.")
    if len(texts) != len(references):
        raise ValueError("target TTS reference count must match the text batch.")
    return list(texts), list(references)


def _encode_text_batch(texts: Sequence[TextItem]) -> list[str]:
    from anydataset.types import TextItem, TextView

    values: list[str] = []
    for item in texts:
        if not isinstance(item, TextItem):
            raise TypeError("MOSS target TTS texts must contain TextItem values.")
        value = item.views.get(TextView.TEXT)
        if not isinstance(value, str) or not value:
            raise ValueError("MOSS target TTS requires non-empty TextView.TEXT.")
        values.append(value)
    return values


def _decode_text_values(values: Sequence[object]) -> list[str]:
    texts: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError("MOSS worker text payload must be a non-empty string.")
        texts.append(value)
    return texts


def _encode_audio_batch(items: Sequence[AudioItem]) -> list[dict[str, object]]:
    return [_encode_audio(item) for item in items]


def _encode_audio(item: AudioItem) -> dict[str, object]:
    from anydataset.types import AudioItem, AudioMeta, AudioView

    if not isinstance(item, AudioItem):
        raise TypeError("MOSS target TTS audio batches must contain AudioItem values.")
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(
            "MOSS target TTS audio requires AudioView.WAVEFORM=(Tensor, sample_rate)."
        )
    waveform, sample_rate = value
    duration = item.meta.get(AudioMeta.DURATION)
    return _waveform_payload(
        waveform,
        sample_rate=sample_rate,
        duration=(
            float(duration)
            if isinstance(duration, (int, float)) and not isinstance(duration, bool)
            else None
        ),
    )


def _waveform_payload(
    waveform: object,
    *,
    sample_rate: object,
    duration: float | None,
) -> dict[str, object]:
    import torch

    if not isinstance(waveform, torch.Tensor):
        raise TypeError("MOSS target TTS waveform must be a Tensor.")
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2 or not waveform.shape[0] or not waveform.shape[-1]:
        raise ValueError("MOSS target TTS waveform must have shape [channel, time].")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise TypeError("MOSS target TTS sample rate must be a positive integer.")
    tensor = waveform.detach().to(device="cpu").contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    _torch_dtype(dtype)
    byte_view = tensor.view(torch.uint8).reshape(-1)
    return {
        "shape": tuple(int(size) for size in tensor.shape),
        "dtype": dtype,
        "data": byte_view.numpy().tobytes(),
        "sample_rate": sample_rate,
        "duration": duration,
    }


def _decode_audio_batch(values: Sequence[object]) -> list[AudioItem]:
    return [_decode_audio(value) for value in values]


def _decode_audio(value: object) -> AudioItem:
    from anydataset.types import AudioItem, AudioMeta, AudioView

    waveform, sample_rate, duration = _decode_waveform(value)
    meta: dict[AudioMeta, object] = {}
    if duration is not None:
        meta[AudioMeta.DURATION] = duration
    return AudioItem(
        views={AudioView.WAVEFORM: (waveform, sample_rate)},
        meta=meta,
    )


def _decode_waveform_batch(values: Sequence[object]) -> list[tuple[Any, int]]:
    return [
        (waveform, sample_rate)
        for waveform, sample_rate, _duration in map(_decode_waveform, values)
    ]


def _decode_waveform(value: object) -> tuple[Any, int, float | None]:
    import torch

    if not isinstance(value, dict):
        raise TypeError("MOSS worker audio payload must be a mapping.")
    shape = value.get("shape")
    dtype_name = value.get("dtype")
    data = value.get("data")
    sample_rate = value.get("sample_rate")
    duration = value.get("duration")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(type(size) is not int or size <= 0 for size in shape)
    ):
        raise ValueError("MOSS worker audio shape must contain two positive integers.")
    if not isinstance(dtype_name, str):
        raise TypeError("MOSS worker audio dtype must be a string.")
    dtype = _torch_dtype(dtype_name)
    if not isinstance(data, bytes):
        raise TypeError("MOSS worker audio data must be bytes.")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise TypeError("MOSS worker audio sample rate must be a positive integer.")
    element_size = torch.empty((), dtype=dtype).element_size()
    expected_bytes = int(shape[0]) * int(shape[1]) * element_size
    if len(data) != expected_bytes:
        raise ValueError("MOSS worker audio byte count does not match its shape.")
    byte_tensor = torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()
    waveform = byte_tensor.view(dtype).reshape(tuple(shape)).contiguous()
    resolved_duration: float | None = None
    if isinstance(duration, (int, float)) and not isinstance(duration, bool):
        resolved_duration = float(duration)
    return waveform, sample_rate, resolved_duration


def _encode_tts_outputs(values: Sequence[object]) -> list[dict[str, object]]:
    import torch

    outputs: list[dict[str, object]] = []
    for value in values:
        waveform = getattr(value, "waveform", None)
        sample_rate = getattr(value, "sample_rate", None)
        duration = getattr(value, "duration", None)
        if not isinstance(waveform, torch.Tensor):
            raise TypeError("MOSS output waveform must be a Tensor.")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise TypeError("MOSS output sample rate must be a positive integer.")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool):
            duration = float(waveform.shape[-1]) / sample_rate
        outputs.append(
            _waveform_payload(
                waveform,
                sample_rate=sample_rate,
                duration=float(duration),
            )
        )
    return outputs


def _torch_dtype(name: str) -> Any:
    import torch

    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    try:
        return dtypes[name]
    except KeyError as error:
        supported = ", ".join(dtypes)
        raise ValueError(
            f"MOSS worker supports waveform dtypes: {supported}."
        ) from error


def _send_value(connection: Connection, request_id: int, value: object) -> bool:
    response = {
        "protocol_version": _PROTOCOL_VERSION,
        "request_id": request_id,
        "status": "ok",
        "value": value,
    }
    try:
        return _send(connection, response)
    except Exception as error:
        return _send_error(connection, request_id, "synthesis", error)


def _send_error(
    connection: Connection,
    request_id: int,
    phase: str,
    error: Exception,
) -> bool:
    response = {
        "protocol_version": _PROTOCOL_VERSION,
        "request_id": request_id,
        "status": "error",
        "error": {
            "phase": phase,
            "type_name": type(error).__name__,
            "message": str(error),
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        },
    }
    return _send(connection, response)


def _send(connection: Connection, response: Mapping[str, object]) -> bool:
    try:
        connection.send(dict(response))
    except (BrokenPipeError, ConnectionError, EOFError, OSError):
        return False
    return True


def _arm_parent_death(parent_pid: int, check_interval: float) -> None:
    if type(parent_pid) is not int or parent_pid <= 1:
        raise ValueError("MOSS worker parent PID must be greater than one.")
    _set_linux_parent_death_signal()
    if os.getppid() != parent_pid:
        os._exit(_PARENT_GONE_EXIT_CODE)
    threading.Thread(
        target=_watch_parent,
        args=(parent_pid, check_interval),
        name="moss-parent-watchdog",
        daemon=True,
    ).start()


def _set_linux_parent_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(1, signal.SIGKILL, 0, 0, 0)
        if result != 0:
            return
    except (AttributeError, OSError):
        return


def _watch_parent(parent_pid: int, check_interval: float) -> None:
    while os.getppid() == parent_pid:
        time.sleep(check_interval)
    os._exit(_PARENT_GONE_EXIT_CODE)


def _snapshot_source(model: str | Path, revision: str) -> str:
    path = Path(model).expanduser()
    if path.exists():
        return str(path.resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=str(model), revision=revision)


def _non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _python_executable(value: str | Path, name: str) -> str:
    path = str(value).strip()
    if not path:
        raise ValueError(f"{name} must be non-empty.")
    executable = shutil.which(str(Path(path).expanduser()))
    if executable is None:
        raise FileNotFoundError(f"{name} does not exist or is not executable: {path!r}.")
    return executable


def _optional_positive_float(value: float | None, name: str) -> float | None:
    return None if value is None else _positive_float(value, name)


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    number = float(value)
    if not number > 0 or number == float("inf"):
        raise ValueError(f"{name} must be finite and positive.")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated MOSS-TTS worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--connection-fd", type=int, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument(
        "--parent-check-interval-seconds",
        type=float,
        required=True,
    )
    return parser


def _main() -> None:
    args = _parser().parse_args()
    _serve(
        args.connection_fd,
        args.parent_pid,
        _positive_float(
            args.parent_check_interval_seconds,
            "MOSS worker parent check interval",
        ),
    )


if __name__ == "__main__":
    _main()


__all__ = [
    "MOSS_RUNTIME_PROFILE",
    "MossProcessError",
    "MossRemoteError",
    "MossTargetTTSProcess",
]
