"""Long-lived entry point for one workspace S2ST generation factory."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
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
    return tuple(f"cuda:{index}" for index in range(len(tokens)))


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
    once: bool = False,
    poll_seconds: float = 5.0,
    status_seconds: float = 60.0,
    batch_size: int = 8,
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
    config = config_from_environment(environment)
    controller = GenerationController(config)
    controller.require_open()
    devices = replica_devices(environment)
    backends = load_backends(factory, config, devices)
    try:
        controller.run(
            factory,
            backends,
            poll_seconds=poll_seconds,
            status_seconds=status_seconds,
            translation_batch_size=batch_size,
            once=once,
        )
    finally:
        _close(backends)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", choices=("translation", "tts"))
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--status-seconds", type=float, default=60.0)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Per-replica translation batch size; ignored by the TTS factory.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return run(
        args.factory,
        environment=os.environ,
        once=args.once,
        poll_seconds=args.poll_seconds,
        status_seconds=args.status_seconds,
        batch_size=args.batch_size,
    )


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


__all__ = ["load_backends", "main", "replica_devices", "run"]
