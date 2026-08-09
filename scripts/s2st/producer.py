"""Run one bounded workspace S2ST view producer step."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .generation import (
    GenerationConfig,
    GenerationController,
    TranslationPartition,
    TranslatorBackend,
    TTSBackend,
    TTSPartition,
    config_from_environment,
    execute_translation_partition,
    execute_tts_partition,
)

_LOGGER = logging.getLogger(__name__)
_DEFAULT_TTS_BATCH_SIZE = 128

Backend = TranslatorBackend | TTSBackend
BackendLoader = Callable[
    [str, GenerationConfig, Sequence[str]],
    tuple[TranslatorBackend, ...] | tuple[TTSBackend, ...],
]


@dataclass(frozen=True)
class _WorkerReady:
    config_hash: str
    load_elapsed_seconds: float


@dataclass(frozen=True)
class _WorkerDone:
    sample_count: int
    elapsed_seconds: float


@dataclass(frozen=True)
class _WorkerClosed:
    peak_memory_allocated_bytes: int | None


@dataclass(frozen=True)
class _WorkerFailure:
    error: str
    traceback: str


@dataclass(frozen=True)
class _BackendIdentity:
    value: str

    def config_hash(self) -> str:
        return self.value


@dataclass
class _Worker:
    physical_device: str
    local_device: str
    process: Any
    connection: Any
    load_elapsed_seconds: float | None = None
    stage_elapsed_seconds: float = 0.0
    sample_count: int = 0
    peak_memory_allocated_bytes: int | None = None


def replica_devices(environment: Mapping[str, str]) -> tuple[str, ...]:
    """Map visible physical devices to process-local CUDA replica ids."""

    return tuple(f"cuda:{index}" for index, _device in enumerate(visible_devices(environment)))


def visible_devices(environment: Mapping[str, str]) -> tuple[str, ...]:
    """Return the physical device ids assigned to this producer process."""

    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        raise RuntimeError(
            "S2ST generation factories require an explicit non-empty "
            "CUDA_VISIBLE_DEVICES assignment."
        )
    tokens = tuple(value.strip() for value in visible.split(","))
    if any(not value for value in tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES must not contain empty device ids.")
    if len(set(tokens)) != len(tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES must not contain duplicate device ids.")
    return tokens


def load_backends(
    factory: str,
    config: GenerationConfig,
    devices: Sequence[str],
) -> tuple[TranslatorBackend, ...] | tuple[TTSBackend, ...]:
    """Load exactly one backend replica on each supplied process-local device."""

    if factory not in {"translation", "speech"}:
        raise ValueError("factory must be translation or speech.")
    if not devices:
        raise ValueError("generation factories require at least one replica device.")
    started = time.monotonic()
    if factory == "translation":
        from scripts.s2st.models import load_translator

        values: tuple[TranslatorBackend, ...] | tuple[TTSBackend, ...] = tuple(
            load_translator(config.translator, device=device) for device in devices
        )
    else:
        from scripts.s2st.models import load_tts

        values = cast(
            tuple[TTSBackend, ...],
            tuple(
                load_tts(
                    config.tts,
                    device=device,
                    speaker_ids=config.tts_speaker_ids,
                )
                for device in devices
            ),
        )
    _event(
        "s2st.factory.loaded",
        factory=factory,
        devices=list(devices),
        replicas=len(values),
        elapsed_seconds=time.monotonic() - started,
    )
    return values


class _BackendPool:
    def __init__(
        self,
        factory: str,
        config: GenerationConfig,
        physical_devices: Sequence[str],
        local_devices: Sequence[str],
        *,
        loader: BackendLoader,
    ) -> None:
        if len(physical_devices) != len(local_devices):
            raise ValueError("physical and local device counts must match.")
        context = multiprocessing.get_context("spawn")
        self.workers: list[_Worker] = []
        self.closed = False
        try:
            for physical_device, local_device in zip(physical_devices, local_devices):
                parent, child = context.Pipe()
                process = context.Process(
                    target=_backend_worker,
                    args=(
                        child,
                        factory,
                        config,
                        local_device,
                        loader,
                    ),
                    name=f"s2st-{factory}-{physical_device}",
                    daemon=False,
                )
                process.start()
                child.close()
                self.workers.append(
                    _Worker(
                        physical_device=physical_device,
                        local_device=local_device,
                        process=process,
                        connection=parent,
                    )
                )
            identities: list[_BackendIdentity] = []
            for worker in self.workers:
                message = self._receive(worker)
                if not isinstance(message, _WorkerReady):
                    raise RuntimeError("S2ST device worker did not report backend readiness.")
                worker.load_elapsed_seconds = message.load_elapsed_seconds
                identities.append(_BackendIdentity(message.config_hash))
            self.backends = tuple(identities)
        except BaseException:
            self.terminate()
            raise

    def run_translation(self, tasks: Sequence[TranslationPartition]) -> None:
        self._run(tasks, TranslationPartition)

    def run_tts(self, tasks: Sequence[TTSPartition]) -> None:
        self._run(tasks, TTSPartition)

    def _run(
        self,
        tasks: Sequence[TranslationPartition] | Sequence[TTSPartition],
        expected: type[TranslationPartition] | type[TTSPartition],
    ) -> None:
        if len(tasks) != len(self.workers):
            raise ValueError("S2ST partition count must match device worker count.")
        for worker, task in zip(self.workers, tasks):
            if not isinstance(task, expected):
                raise TypeError("S2ST device worker received the wrong partition type.")
            worker.connection.send(task)
        try:
            for worker in self.workers:
                message = self._receive(worker)
                if not isinstance(message, _WorkerDone):
                    raise RuntimeError("S2ST device worker did not complete its partition.")
                worker.stage_elapsed_seconds += message.elapsed_seconds
                worker.sample_count += message.sample_count
            self.close()
        except BaseException:
            self.terminate()
            raise

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        errors: list[BaseException] = []
        closing: list[bool] = []
        for worker in self.workers:
            try:
                worker.connection.send("close")
                closing.append(True)
            except (BrokenPipeError, EOFError, OSError) as error:
                closing.append(False)
                errors.append(error)
        for worker, receive_close in zip(self.workers, closing):
            acknowledged = False
            if receive_close:
                try:
                    message = self._receive(worker)
                    if not isinstance(message, _WorkerClosed):
                        raise RuntimeError("S2ST device worker did not close cleanly.")
                    worker.peak_memory_allocated_bytes = (
                        message.peak_memory_allocated_bytes
                    )
                    acknowledged = True
                except BaseException as error:
                    errors.append(error)
            worker.process.join(timeout=30)
            if worker.process.is_alive():
                worker.process.terminate()
                worker.process.join(timeout=10)
                if acknowledged:
                    _event(
                        "s2st.worker.forced_exit",
                        device=worker.local_device,
                        reason="process remained alive after close acknowledgement",
                    )
                else:
                    errors.append(
                        RuntimeError(f"S2ST device worker {worker.local_device} hung.")
                    )
                if worker.process.is_alive():
                    errors.append(
                        RuntimeError(
                            f"S2ST device worker {worker.local_device} "
                            "survived termination."
                        )
                    )
            worker.connection.close()
        if errors:
            raise errors[0]

    def terminate(self) -> None:
        self.closed = True
        for worker in self.workers:
            if worker.process.is_alive():
                worker.process.terminate()
        for worker in self.workers:
            worker.process.join(timeout=10)
            worker.connection.close()

    def summaries(self) -> list[dict[str, object]]:
        return [
            {
                "device": worker.physical_device,
                "local_device": worker.local_device,
                "load_elapsed_seconds": worker.load_elapsed_seconds,
                "stage_elapsed_seconds": worker.stage_elapsed_seconds,
                "sample_count": worker.sample_count,
                "peak_memory_allocated_bytes": worker.peak_memory_allocated_bytes,
            }
            for worker in self.workers
        ]

    @staticmethod
    def _receive(worker: _Worker, *, timeout: float = 3600.0) -> object:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if worker.connection.poll(0.1):
                try:
                    message = worker.connection.recv()
                except EOFError as error:
                    raise RuntimeError(
                        f"S2ST device worker {worker.local_device} closed its pipe."
                    ) from error
                if isinstance(message, _WorkerFailure):
                    raise RuntimeError(
                        f"S2ST device worker {worker.local_device} failed: "
                        f"{message.error}\n{message.traceback}"
                    )
                return message
            if not worker.process.is_alive():
                raise RuntimeError(
                    f"S2ST device worker {worker.local_device} exited with "
                    f"code {worker.process.exitcode}."
                )
        raise TimeoutError(f"S2ST device worker {worker.local_device} timed out.")


def _backend_worker(
    connection: Any,
    factory: str,
    config: GenerationConfig,
    device: str,
    loader: BackendLoader,
) -> None:
    backend: Backend | None = None
    try:
        _reset_peak_memory(device)
        load_started = time.monotonic()
        loaded = loader(factory, config, (device,))
        if len(loaded) != 1:
            raise ValueError("S2ST device workers require exactly one backend.")
        backend = loaded[0]
        config_hash = getattr(backend, "config_hash", None)
        identity = (
            config_hash()
            if callable(config_hash)
            else f"{type(backend).__module__}.{type(backend).__qualname__}"
        )
        if not isinstance(identity, str) or not identity:
            raise ValueError("backend config_hash() must return a non-empty string.")
        connection.send(
            _WorkerReady(
                config_hash=identity,
                load_elapsed_seconds=time.monotonic() - load_started,
            )
        )
        while True:
            message = connection.recv()
            if message == "close":
                _close((backend,))
                backend = None
                connection.send(
                    _WorkerClosed(
                        peak_memory_allocated_bytes=_peak_memory(device),
                    )
                )
                return
            stage_started = time.monotonic()
            if isinstance(message, TranslationPartition):
                if factory != "translation":
                    raise ValueError("TTS worker received a translation partition.")
                execute_translation_partition(cast(TranslatorBackend, backend), message)
            elif isinstance(message, TTSPartition):
                if factory != "speech":
                    raise ValueError("translation worker received a TTS partition.")
                execute_tts_partition(cast(TTSBackend, backend), message)
            else:
                raise TypeError("S2ST device worker received an unsupported message.")
            connection.send(
                _WorkerDone(
                    sample_count=len(message.indexes),
                    elapsed_seconds=time.monotonic() - stage_started,
                )
            )
    except BaseException as error:
        with suppress(BrokenPipeError, EOFError, OSError):
            connection.send(
                _WorkerFailure(
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )
            )
    finally:
        if backend is not None:
            with suppress(Exception):
                _close((backend,))
        connection.close()


def run(
    factory: str,
    *,
    environment: Mapping[str, str],
    batch_size: int | None = None,
    backend_loader: BackendLoader | None = None,
) -> int:
    if "S2ST_FAKE_BACKEND" in environment:
        raise ValueError(
            "S2ST_FAKE_BACKEND is not supported by the production producer; "
            "fake backends are test-only."
        )
    configured = environment.get("S2ST_FACTORY")
    if configured is not None and configured != factory:
        raise ValueError(
            f"factory argument {factory!r} does not match S2ST_FACTORY {configured!r}."
        )
    options = _factory_options(environment)
    resolved_batch_size = _batch_size(factory, options, batch_size)
    commit_samples = _commit_samples(factory, options)
    num_workers = _num_workers(environment)
    config = (
        config_from_environment(
            environment,
            tts_options={name: value for name, value in options.items() if name != "batch_size"},
        )
        if factory == "speech"
        else config_from_environment(environment)
    )
    controller = GenerationController(config)
    if factory in {"source", "translation", "speech"}:
        controller.require_open()
    physical_devices = (
        _optional_visible_devices(environment)
        if factory in {"source", "translation_filter"}
        else visible_devices(environment)
    )
    devices = tuple(f"cuda:{index}" for index in range(len(physical_devices)))
    started = time.monotonic()
    load_elapsed: float | None = None
    load_started: float | None = None
    step_started: float | None = None
    step_elapsed: float | None = None
    step = None
    error: BaseException | None = None
    close_error: BaseException | None = None
    pool: _BackendPool | None = None
    try:
        if factory in {"source", "translation_filter", "speech_filter"}:
            step_started = time.monotonic()
            decision_options = dict(options)
            decision_options["batch_size"] = resolved_batch_size
            if factory == "source":
                step = controller.source_once(
                    commit_samples=commit_samples,
                    num_workers=num_workers,
                    decision_options=decision_options,
                )
            else:
                step = controller.produce(
                    factory,
                    (),
                    num_workers=num_workers,
                    quality_options=decision_options,
                )
        else:
            load_started = time.monotonic()
            pool = _BackendPool(
                factory,
                config,
                physical_devices,
                devices,
                loader=load_backends if backend_loader is None else backend_loader,
            )
            load_elapsed = time.monotonic() - load_started
            _event(
                "s2st.factory.loaded",
                factory=factory,
                devices=list(devices),
                replicas=len(devices),
                elapsed_seconds=load_elapsed,
            )
            step_started = time.monotonic()
            step = controller.produce(
                factory,
                cast(
                    Sequence[TranslatorBackend] | Sequence[TTSBackend],
                    pool.backends,
                ),
                translation_batch_size=resolved_batch_size,
                tts_batch_size=resolved_batch_size,
                commit_samples=commit_samples,
                num_workers=num_workers,
                translation_runner=(
                    pool.run_translation if factory == "translation" else None
                ),
                tts_runner=pool.run_tts if factory == "speech" else None,
            )
        step_elapsed = time.monotonic() - step_started
    except BaseException as exc:
        if load_started is not None and load_elapsed is None:
            load_elapsed = time.monotonic() - load_started
        if step_started is not None:
            step_elapsed = time.monotonic() - step_started
        error = exc
        raise
    finally:
        if pool is not None:
            try:
                pool.close()
            except BaseException as exc:
                close_error = exc
                if error is None:
                    error = exc
        _write_profile(
            environment,
            factory=factory,
            physical_devices=physical_devices,
            devices=devices,
            options=options,
            batch_size=resolved_batch_size,
            num_workers=num_workers,
            started=started,
            load_elapsed=load_elapsed,
            step_elapsed=step_elapsed,
            step=step,
            error=error,
            workers=[] if pool is None else pool.summaries(),
        )
        if close_error is not None and error is close_error:
            raise close_error
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "factory",
        choices=(
            "source",
            "translation",
            "translation_filter",
            "speech",
            "speech_filter",
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the selected factory batch size.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return run(
        args.factory,
        environment=os.environ,
        batch_size=args.batch_size,
    )


def _factory_options(environment: Mapping[str, str]) -> dict[str, object]:
    raw = environment.get("S2ST_FACTORY_OPTIONS_JSON")
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("S2ST_FACTORY_OPTIONS_JSON must contain valid JSON.") from error
    if not isinstance(value, Mapping):
        raise TypeError("S2ST_FACTORY_OPTIONS_JSON must contain a mapping.")
    options = dict(value)
    if any(not isinstance(name, str) or not name for name in options):
        raise TypeError("S2ST factory option names must be non-empty strings.")
    return options


def _batch_size(
    factory: str,
    options: Mapping[str, object],
    override: int | None,
) -> int:
    if factory in {"source", "translation_filter", "speech_filter"}:
        unknown = set(options) - {
            "batch_size",
            "commit_samples",
            "device",
            "max_shard_samples",
            "prefetch_factor",
            "rebuild",
            "runtime",
            "worker_timeout",
            "write_prefetch",
            "write_workers",
        }
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unsupported {factory} factory options: {names}.")
        default = 1 if factory == "speech_filter" else 1024
        value = options.get("batch_size", default) if override is None else override
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{factory} batch_size must be a positive integer.")
        return value
    if factory == "speech":
        value = options.get("batch_size", _DEFAULT_TTS_BATCH_SIZE)
        if override is not None:
            value = override
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("TTS batch_size must be a positive integer.")
        return value
    unknown = set(options) - {"batch_size", "commit_samples"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unsupported translation factory options: {names}.")
    value = options.get("batch_size", 8) if override is None else override
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("translation batch_size must be a positive integer.")
    return value


def _commit_samples(factory: str, options: Mapping[str, object]) -> int | None:
    if factory not in {"source", "translation"}:
        return None
    value = options.get("commit_samples")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{factory} commit_samples must be a positive integer.")
    return value


def _optional_visible_devices(environment: Mapping[str, str]) -> tuple[str, ...]:
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return ()
    return visible_devices(environment)


def _num_workers(environment: Mapping[str, str]) -> int:
    raw = environment.get("S2ST_NUM_WORKERS", "0")
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError("S2ST_NUM_WORKERS must be a non-negative integer.") from error
    if value < 0 or str(value) != raw.strip():
        raise ValueError("S2ST_NUM_WORKERS must be a non-negative integer.")
    return value


def _reset_peak_memory(device: str) -> None:
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)


def _peak_memory(device: str) -> int | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated(device))


def _write_profile(
    environment: Mapping[str, str],
    *,
    factory: str,
    physical_devices: Sequence[str],
    devices: Sequence[str],
    options: Mapping[str, object],
    batch_size: int,
    num_workers: int,
    started: float,
    load_elapsed: float | None,
    step_elapsed: float | None,
    step: object | None,
    error: BaseException | None,
    workers: Sequence[Mapping[str, object]],
) -> None:
    path_value = environment.get("S2ST_PROFILE_PATH")
    if path_value is None or not path_value.strip():
        return
    profile: dict[str, object] = {
        "factory": factory,
        "devices": list(physical_devices),
        "local_devices": list(devices),
        "options": dict(options),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "elapsed_seconds": time.monotonic() - started,
        "load_elapsed_seconds": load_elapsed,
        "step_elapsed_seconds": step_elapsed,
        "peak_memory_allocated_bytes": {
            str(worker["device"]): peak
            for worker in workers
            if (peak := worker.get("peak_memory_allocated_bytes")) is not None
        },
        "workers": list(workers),
        "status": "failed" if error is not None else "completed",
    }
    if step is not None:
        action = getattr(step, "action", None)
        if action is not None:
            profile["action"] = getattr(action, "value", str(action))
        details = getattr(step, "details", None)
        if isinstance(details, Mapping) and details:
            profile["details"] = dict(details)
    manifest = getattr(step, "manifest", None)
    if manifest is not None:
        added = int(manifest.added_pairs)
        total = int(manifest.total_pairs)
        profile.update(
            added_pairs=added,
            added_sources=int(manifest.added_sources),
            total_pairs=total,
            pairs_per_second=(
                None if step_elapsed is None or step_elapsed <= 0 else added / step_elapsed
            ),
        )
    if error is not None:
        profile["error"] = f"{type(error).__name__}: {error}"
    path = Path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(profile, sort_keys=True) + "\n")


def _close(backends: Sequence[object]) -> None:
    errors: list[Exception] = []
    for backend in backends:
        close = getattr(backend, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except Exception as error:
            errors.append(error)
    if errors:
        raise errors[0]


def _event(name: str, **values: object) -> None:
    _LOGGER.info("%s %s", name, json.dumps(values, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["load_backends", "main", "replica_devices", "run", "visible_devices"]
