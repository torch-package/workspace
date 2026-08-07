"""Run one bounded workspace S2ST snapshot producer step."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from .generation import (
    GenerationConfig,
    GenerationController,
    TranslatorBackend,
    TTSBackend,
    config_from_environment,
)

_LOGGER = logging.getLogger(__name__)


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
    """Load one backend replica per process-local visible device."""

    if factory not in {"translation", "tts"}:
        raise ValueError("factory must be translation or tts.")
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


def run(
    factory: str,
    *,
    environment: Mapping[str, str],
    batch_size: int | None = None,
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
    config = (
        config_from_environment(environment, tts_options=options)
        if factory == "tts"
        else config_from_environment(environment)
    )
    controller = GenerationController(config)
    controller.require_open()
    physical_devices = visible_devices(environment)
    devices = tuple(f"cuda:{index}" for index in range(len(physical_devices)))
    started = time.monotonic()
    load_elapsed: float | None = None
    load_started: float | None = None
    step_started: float | None = None
    step_elapsed: float | None = None
    step = None
    error: BaseException | None = None
    close_error: BaseException | None = None
    backends: Sequence[object] = ()
    try:
        _reset_peak_memory()
        load_started = time.monotonic()
        backends = load_backends(factory, config, devices)
        load_elapsed = time.monotonic() - load_started
        step_started = time.monotonic()
        step = controller.produce(
            factory,
            cast(Sequence[TranslatorBackend] | Sequence[TTSBackend], backends),
            translation_batch_size=resolved_batch_size,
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
        if backends:
            try:
                _close(backends)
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
            started=started,
            load_elapsed=load_elapsed,
            step_elapsed=step_elapsed,
            step=step,
            error=error,
        )
        if close_error is not None and error is close_error:
            raise close_error
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", choices=("translation", "tts"))
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the translation batch size from the factory spec.",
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
    if factory == "tts":
        if override is not None:
            raise ValueError("--batch-size is only supported by the translation factory.")
        if "batch_size" in options:
            raise ValueError("TTS factory options do not support batch_size yet.")
        return 8
    unknown = set(options) - {"batch_size"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unsupported translation factory options: {names}.")
    value = options.get("batch_size", 8) if override is None else override
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("translation batch_size must be a positive integer.")
    return value


def _reset_peak_memory() -> None:
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    torch.cuda.init()
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)


def _peak_memory(physical_devices: Sequence[str]) -> dict[str, int]:
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    count = torch.cuda.device_count()
    if count != len(physical_devices):
        raise RuntimeError(
            "torch CUDA device count does not match CUDA_VISIBLE_DEVICES: "
            f"{count} != {len(physical_devices)}."
        )
    return {
        device: int(torch.cuda.max_memory_allocated(index))
        for index, device in enumerate(physical_devices)
    }


def _write_profile(
    environment: Mapping[str, str],
    *,
    factory: str,
    physical_devices: Sequence[str],
    devices: Sequence[str],
    options: Mapping[str, object],
    started: float,
    load_elapsed: float | None,
    step_elapsed: float | None,
    step: object | None,
    error: BaseException | None,
) -> None:
    path_value = environment.get("S2ST_PROFILE_PATH")
    if path_value is None or not path_value.strip():
        return
    profile: dict[str, object] = {
        "factory": factory,
        "devices": list(physical_devices),
        "local_devices": list(devices),
        "options": dict(options),
        "elapsed_seconds": time.monotonic() - started,
        "load_elapsed_seconds": load_elapsed,
        "step_elapsed_seconds": step_elapsed,
        "peak_memory_allocated_bytes": _peak_memory(physical_devices),
        "status": "failed" if error is not None else "completed",
    }
    if step is not None:
        action = getattr(step, "action", None)
        if action is not None:
            profile["action"] = getattr(action, "value", str(action))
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
