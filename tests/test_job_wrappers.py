from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
WAVEFORM_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/waveform.sh"
SPEECH_JOB = ROOT / "jobs/wmt19/qwen_tts/translation_speech.sh"
TOKENIZER_JOB = ROOT / "jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh"


def _environment(tmp_path: Path) -> tuple[dict[str, str], Path]:
    capture = tmp_path / "arguments.txt"
    python = tmp_path / "python"
    python.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$JOB_ARGUMENTS_CAPTURE"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        {
            "JOB_ARGUMENTS_CAPTURE": str(capture),
            "QWEN_TTS_SPEAKER_GRID_LIMIT": "10000",
            "QWEN_TTS_SPEAKER_GRID_OFFSET": "0",
            "WORKSPACE_ENV_INITIALIZED": "1",
            "WORKSPACE_PYTHON": str(python),
            "WORKSPACE_ROOT": str(ROOT),
        }
    )
    return environment, capture


def _run(job: Path, arguments: list[str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    environment, _capture = _environment(tmp_path)
    return subprocess.run(
        ["bash", str(job), *arguments],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    "option",
    [
        "--offset",
        "--limit",
        "--split",
        "--raw-source",
        "--source-filter",
        "--role",
        "--speaker-id",
        "--output-dir",
        "--staging-dir",
    ],
)
@pytest.mark.parametrize("suffix", ["", "=changed"])
def test_waveform_job_rejects_semantic_axis_overrides(
    option: str,
    suffix: str,
    tmp_path: Path,
) -> None:
    result = _run(WAVEFORM_JOB, [f"{option}{suffix}"], tmp_path)

    assert result.returncode == 2
    assert f"{option} is fixed by this launcher" in result.stderr


def test_waveform_job_forwards_execution_options(tmp_path: Path) -> None:
    environment, capture = _environment(tmp_path)
    result = subprocess.run(
        ["bash", str(WAVEFORM_JOB), "--device", "cuda:1", "--batch-size", "7"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert capture.read_text(encoding="utf-8").splitlines()[-4:] == [
        "--device",
        "cuda:1",
        "--batch-size",
        "7",
    ]


@pytest.mark.parametrize(
    ("job", "prefix"),
    [
        (SPEECH_JOB, ["zh-en"]),
        (TOKENIZER_JOB, ["zh-en", "bicodec"]),
    ],
)
@pytest.mark.parametrize("provider", ["--provider", "--provider=moss"])
def test_qwen_translation_speech_jobs_reject_provider_overrides(
    job: Path,
    prefix: list[str],
    provider: str,
    tmp_path: Path,
) -> None:
    result = _run(job, [*prefix, provider], tmp_path)

    assert result.returncode == 2
    assert "--provider is fixed by this launcher" in result.stderr


@pytest.mark.parametrize(
    ("job", "prefix", "module"),
    [
        (SPEECH_JOB, ["zh-en"], "scripts.wmt19.translation_speech"),
        (
            TOKENIZER_JOB,
            ["zh-en", "bicodec"],
            "scripts.wmt19.translation_speech_tokenizer",
        ),
    ],
)
def test_qwen_translation_speech_jobs_forward_execution_options(
    job: Path,
    prefix: list[str],
    module: str,
    tmp_path: Path,
) -> None:
    environment, capture = _environment(tmp_path)
    result = subprocess.run(
        ["bash", str(job), *prefix, "--device", "cuda:1"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[:3] == ["-m", module, "produce"]
    assert arguments[-2:] == ["--device", "cuda:1"]
