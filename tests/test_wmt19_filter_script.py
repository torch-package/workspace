from __future__ import annotations

from scripts.wmt19 import filter as script


def test_config_accepts_explicit_filter_input_id() -> None:
    args = script.parse_args(
        [
            "--split",
            "train[:4096]",
            "--input-id",
            "wmt19-model-v1-probe-125-bs256",
            "--devices",
            "cuda:0,cuda:1",
        ]
    )

    config = script.config_from_args(args)

    assert config.input_id == "wmt19-model-v1-probe-125-bs256"
    assert config.devices == ("cuda:0", "cuda:1")
