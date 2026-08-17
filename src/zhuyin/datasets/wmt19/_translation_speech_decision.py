"""Decision identity for speech derived from WMT19 translation branches."""

from __future__ import annotations

import hashlib
import json

from anydataset.types import AudioView


def decision_input_id(
    *,
    branch: str,
    speech_input_id: str,
    speech_provider_id: str,
    speech_output: AudioView,
) -> str:
    """Build the stable physical-speech decision identity for one branch."""

    if not isinstance(speech_provider_id, str) or not speech_provider_id:
        raise ValueError("speech_provider_id must be a non-empty string.")
    if not isinstance(speech_output, AudioView):
        raise TypeError("speech_output must be an AudioView.")
    payload = {
        "branch": branch,
        "speech": {
            "input_id": speech_input_id,
            "output": speech_output.value,
            "provider_id": speech_provider_id,
        },
    }
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "wmt19-translation-speech-quality-v3:" + hashlib.sha256(encoded).hexdigest()


__all__ = ["decision_input_id"]
