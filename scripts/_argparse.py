"""Shared strict argparse value parsers for workspace workflows."""

from __future__ import annotations

import argparse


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
    if parsed <= 0 or parsed != parsed or parsed in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


__all__ = [
    "non_negative_int",
    "optional_positive_int",
    "positive_float",
    "positive_int",
]
