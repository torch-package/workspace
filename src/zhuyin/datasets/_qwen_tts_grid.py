"""Compatibility imports for the public Qwen TTS speaker-grid contract.

New code should import :mod:`zhuyin.datasets.qwen_tts_grid`. This private
module remains only as a temporary compatibility layer.
"""

from __future__ import annotations

from zhuyin.datasets.qwen_tts_grid import *  # noqa: F403
