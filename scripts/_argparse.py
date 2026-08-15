"""Shared strict argparse value parsers for workspace workflows."""

from __future__ import annotations

import argparse
import math


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def optional_positive_int(value: str) -> int | None:
    if value.lower() == "none":
        return None
    return positive_int(value)


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


__all__ = [
    "non_negative_int",
    "non_negative_float",
    "optional_positive_int",
    "positive_float",
    "positive_int",
]
