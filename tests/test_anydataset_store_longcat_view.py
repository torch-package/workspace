from __future__ import annotations

from pathlib import Path

from anydataset.types import Modality, Role, TextMeta, TextView

from scripts.anydataset_store import longcat_view as script


def test_parse_args_requires_input_and_output(tmp_path: Path) -> None:
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "output"),
    ])

    assert args.input_dir == tmp_path / "input"
    assert args.output_dir == tmp_path / "output"
    assert args.split == "train"
    assert args.batch_size == 1


def test_config_from_args_resolves_input_and_output(tmp_path: Path) -> None:
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "output"),
        "--split",
        "dev",
        "--batch-size",
        "4",
    ])

    config = script.config_from_args(args)

    assert config.input_dir == (tmp_path / "input").resolve()
    assert config.output_dir == (tmp_path / "output").resolve()
    assert config.split == "dev"
    assert config.batch_size == 4
    assert script.run_config(config)["output_dir"] == str((tmp_path / "output").resolve())


def test_flat_text_schema_preserves_speaker_grid_metadata() -> None:
    schema = script.flat_text_schema()
    req = schema[(Role.DEFAULT, Modality.TEXT)]

    assert req.views == frozenset({TextView.TEXT, TextView.SPEAKERS})
    assert req.meta == frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG})
