"""Chown bicodec EN catalog if needed, then compose-validate glm4 seg 1693 indices."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from anydataset.types import AudioMeta, Modality, Role

from zhuyin.datasets.emilia import Emilia
from zhuyin.env import asset_root

_PROBE = (5_644_291, 5_647_449, 5_648_380, 5_648_386)


def main(argv: Sequence[str] | None = None) -> int:
    del argv
    started = time.monotonic()
    bicodec_catalog = asset_root("emilia/tokenized") / "bicodec" / "en" / "train" / "catalog.json"
    glm4_catalog = asset_root("emilia/tokenized") / "glm4" / "en" / "train" / "catalog.json"
    for path in (bicodec_catalog, glm4_catalog):
        _ensure_readable(path)
        _log("catalog", started, path=str(path), **_stat(path))

    resource = Emilia(split="train", language="en", subset="emilia")
    glm4 = resource.tokenize("glm4").load()
    bicodec = resource.tokenize("bicodec").load()
    try:
        from speech_to_speech.datamodule.dataset.workspace import MonolingualCodecDataset

        composed = MonolingualCodecDataset(
            glm4,
            bicodec,
            input_codec="glm4",
            output_codec="bicodec",
        )
        _log(
            "opened",
            started,
            glm4_len=len(glm4),
            bicodec_len=len(bicodec),
            composed_len=len(composed),
        )
        results = []
        for gi in _PROBE:
            sample = composed[gi]
            audio = sample[(Role.TARGET, Modality.AUDIO)]
            entry = {
                "index": gi,
                "duration": cast("Mapping[Any, Any]", audio.meta).get(AudioMeta.DURATION),
                "views": sorted(str(view) for view in audio.views),
                "sample_id": composed.sample_id(gi),
            }
            results.append(entry)
            _log("probe_ok", started, **entry)
        print(json.dumps({"ok": True, "probes": results}, indent=2, sort_keys=True))
        return 0
    finally:
        for dataset in (glm4, bicodec):
            close = getattr(dataset, "close", None)
            if callable(close):
                close()


def _ensure_readable(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    # Task pods run as root and can read mode-600 root files; still normalize
    # ownership so bastion uid 1030 can open the catalogs later.
    if os.geteuid() == 0:
        st = path.stat()
        if st.st_uid != 1030 or st.st_gid != 1030 or (st.st_mode & 0o777) != 0o664:
            os.chown(path, 1030, 1030)
            os.chmod(path, 0o664)
    path.read_text(encoding="utf-8")


def _stat(path: Path) -> dict[str, object]:
    st = path.stat()
    return {"uid": st.st_uid, "gid": st.st_gid, "mode": oct(st.st_mode & 0o777)}


def _log(stage: str, started: float, **fields: object) -> None:
    payload = {"stage": stage, "elapsed_s": round(time.monotonic() - started, 3), **fields}
    print(
        f"EMILIA_COMPOSE_VALIDATE {json.dumps(payload, ensure_ascii=False, default=str)}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
