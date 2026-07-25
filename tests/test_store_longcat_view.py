from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from anydataset.types import Modality, Role, TextMeta, TextView

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_store_longcat_view.py"
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_store_longcat_view", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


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


def test_flat_text_schema_preserves_role_speaker_metadata() -> None:
    schema = script.flat_text_schema()
    req = schema[(Role.DEFAULT, Modality.TEXT)]

    assert req.views == frozenset({TextView.TEXT, TextView.SPEAKERS})
    assert req.meta == frozenset({TextMeta.SOURCE_INDEX})
