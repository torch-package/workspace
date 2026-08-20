from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "environments" / "_common" / "install.sh"


def _target_python(prefix: Path) -> Path:
    target = prefix / "bin" / "python"
    target.parent.mkdir(parents=True)
    target.write_text(
        f"#!{sys.executable}\n"
        "from __future__ import annotations\n"
        "import json\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args == ['-c', 'import sys; print(sys.prefix)']:\n"
        "    print(os.environ['FAKE_TARGET_PREFIX'])\n"
        "    raise SystemExit(0)\n"
        "if args[:2] == ['-m', 'pip']:\n"
        "    path_log = os.environ.get('FAKE_PIP_PATH_LOG')\n"
        "    if path_log:\n"
        "        Path(path_log).write_text(\n"
        "            json.dumps({name: os.environ.get(name) for name in ('PATH', 'CUDA_HOME', 'CUDA_PATH', 'CUDACXX', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL')}),\n"
        "            encoding='utf-8',\n"
        "        )\n"
        "    raise SystemExit(0)\n"
        "if args and Path(args[0]).name == 'verify.py':\n"
        "    raise SystemExit(0)\n"
        "real = os.environ['FAKE_REAL_PYTHON']\n"
        "os.execv(real, [real, *args])\n",
        encoding="utf-8",
    )
    target.chmod(0o755)
    return target


def _conda_executable(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "conda.json"
    executable = tmp_path / "conda"
    executable.write_text(
        f"#!{sys.executable}\n"
        "from __future__ import annotations\n"
        "import json\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "requirements = Path(args[args.index('--file') + 1]).read_text().splitlines()\n"
        "Path(os.environ['FAKE_CONDA_LOG']).write_text(\n"
        "    json.dumps({'args': args, 'requirements': requirements}),\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable, log


def _environment(prefix: Path, conda: Path, log: Path) -> dict[str, str]:
    return {
        **os.environ,
        "FAKE_CONDA_LOG": str(log),
        "FAKE_REAL_PYTHON": sys.executable,
        "FAKE_TARGET_PREFIX": str(prefix),
        "WORKSPACE_CONDA_EXE": str(conda),
    }


@pytest.mark.parametrize(
    ("profile_id", "requirements"),
    (
        ("speech_quality", ["ffmpeg==6.1.1", "cuda-nvcc==12.9.86"]),
        ("longcat", ["ffmpeg==6.1.1", "cuda-nvcc==12.9.86"]),
        ("moss_torch", ["ffmpeg==6.1.1"]),
    ),
)
def test_native_dependency_profiles_install_conda_requirements(
    tmp_path: Path,
    profile_id: str,
    requirements: list[str],
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "conda-meta").mkdir(parents=True)
    target = _target_python(prefix)
    conda, log = _conda_executable(tmp_path)

    subprocess.run(
        [str(INSTALLER), profile_id, str(target)],
        check=True,
        env=_environment(prefix, conda, log),
    )

    call = cast(dict[str, Any], json.loads(log.read_text(encoding="utf-8")))
    args = cast(list[str], call["args"])
    assert args[:4] == ["install", "--yes", "--prefix", str(prefix)]
    assert args[4] == "--file"
    assert len(args) == 6
    assert call["requirements"] == requirements


def test_installer_exposes_target_prefix_bin_to_build_backends(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "conda-meta").mkdir(parents=True)
    target = _target_python(prefix)
    (prefix / "bin" / "nvcc").touch()
    (prefix / "bin" / "nvcc").chmod(0o755)
    conda, log = _conda_executable(tmp_path)
    path_log = tmp_path / "pip-path.txt"
    environment = _environment(prefix, conda, log)
    environment["FAKE_PIP_PATH_LOG"] = str(path_log)
    environment["PIP_EXTRA_INDEX_URL"] = "https://pypi.ngc.nvidia.com"

    subprocess.run(
        [str(INSTALLER), "speech_quality", str(target)],
        check=True,
        env=environment,
    )

    build_environment = cast(dict[str, str], json.loads(path_log.read_text(encoding="utf-8")))
    assert build_environment["PATH"].split(":", 1)[0] == str(prefix / "bin")
    assert build_environment["CUDA_HOME"] == str(prefix)
    assert build_environment["CUDA_PATH"] == str(prefix)
    assert build_environment["CUDACXX"] == str(prefix / "bin" / "nvcc")
    assert build_environment["PIP_INDEX_URL"] == "https://pypi.org/simple"
    assert build_environment["PIP_EXTRA_INDEX_URL"] is None


def test_runtime_without_native_dependencies_does_not_call_conda(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    target = _target_python(prefix)
    conda, log = _conda_executable(tmp_path)
    source = tmp_path / "GLM-4-Voice" / "speech_tokenizer"
    source.mkdir(parents=True)
    (source / "modeling_whisper.py").touch()
    environment = _environment(prefix, conda, log)
    environment["GLM4_VOICE_SOURCE_ROOT"] = str(source.parent)

    subprocess.run(
        [str(INSTALLER), "glm4", str(target)],
        check=True,
        env=environment,
    )

    assert not log.exists()


def test_native_dependencies_require_a_conda_managed_prefix(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    target = _target_python(prefix)
    conda, log = _conda_executable(tmp_path)

    result = subprocess.run(
        [str(INSTALLER), "speech_quality", str(target)],
        capture_output=True,
        text=True,
        env=_environment(prefix, conda, log),
    )

    assert result.returncode == 2
    assert "requires a Conda-managed prefix" in result.stderr
    assert str(prefix) in result.stderr
    assert not log.exists()


def test_native_dependencies_require_a_conda_executable(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "conda-meta").mkdir(parents=True)
    target = _target_python(prefix)
    missing_conda = tmp_path / "missing-conda"
    log = tmp_path / "conda.json"

    result = subprocess.run(
        [str(INSTALLER), "speech_quality", str(target)],
        capture_output=True,
        text=True,
        env=_environment(prefix, missing_conda, log),
    )

    assert result.returncode == 2
    assert "requires conda; set WORKSPACE_CONDA_EXE" in result.stderr
    assert not log.exists()
