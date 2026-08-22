from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
WAVEFORM_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/waveform.sh"
SPEAKER_GRID_SMOKE_JOB = ROOT / "jobs/qwen_tts/speaker_grid/smoke.sh"
SPEAKER_GRID_BPE_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/bpe.sh"
SPEAKER_GRID_BICODEC_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/bicodec.sh"
SPEAKER_GRID_DAC_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/dac.sh"
SPEAKER_GRID_GLM4_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/glm4.sh"
SPEAKER_GRID_LONGCAT_JOB = ROOT / "jobs/wmt19/qwen_tts/speaker_grid/longcat.sh"
COMMON_VOICE_LONGCAT_JOB = ROOT / "jobs/common_voice/tokenizer/longcat.sh"
SPEECH_JOB = ROOT / "jobs/wmt19/qwen_tts/translation_speech.sh"
TOKENIZER_JOB = ROOT / "jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh"
QWEN_TRANSLATION_JOB = ROOT / "jobs/wmt19/translation/qwen3.sh"
TRANSLATION_PROBE_JOB = ROOT / "jobs/wmt19/translation/probe.sh"
TRANSLATION_FILTER_JOB = ROOT / "jobs/wmt19/translation/filter/model_v2.sh"
SPEECH_AUDIT_JOB = ROOT / "jobs/wmt19/translation/speech/audit.sh"
SPEECH_TOKENIZER_JOB = ROOT / "jobs/wmt19/translation/speech/tokenize.sh"
SPEECH_PRODUCE_JOB = ROOT / "jobs/wmt19/translation/speech/produce.sh"


def _environment(tmp_path: Path) -> tuple[dict[str, str], Path]:
    capture = tmp_path / "arguments.txt"
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" > "$JOB_ARGUMENTS_CAPTURE"\n'
        'if [[ -n "${JOB_PROFILE_CAPTURE:-}" ]]; then\n'
        '  printf "%s\\n" "$WORKSPACE_PROFILE_ID" > "$JOB_PROFILE_CAPTURE"\n'
        "fi\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        {
            "JOB_ARGUMENTS_CAPTURE": str(capture),
            "WORKSPACE_ENV_INITIALIZED": "1",
            "WORKSPACE_PYTHON": str(python),
            "WORKSPACE_ROOT": str(ROOT),
        }
    )
    return environment, capture


def test_translation_filter_retries_transient_producer_failure(tmp_path: Path) -> None:
    attempts = tmp_path / "attempts"
    python = tmp_path / "retry-python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" != *"scripts.wmt19.translation_filter"* ]]; then exit 0; fi\n'
        'count=0; [[ -f "$FILTER_ATTEMPTS_CAPTURE" ]] && count="$(<"$FILTER_ATTEMPTS_CAPTURE")"\n'
        'count=$((count + 1)); printf "%s" "$count" > "$FILTER_ATTEMPTS_CAPTURE"\n'
        'if [[ "$count" -eq 1 ]]; then exit 87; fi\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        {
            "FILTER_ATTEMPTS_CAPTURE": str(attempts),
            "WMT19_FILTER_ATTEMPTS": "2",
            "WMT19_FILTER_RETRY_DELAY_SECONDS": "0",
            "WORKSPACE_ENV_INITIALIZED": "1",
            "WORKSPACE_PYTHON": str(python),
            "WORKSPACE_ROOT": str(ROOT),
        }
    )
    result = subprocess.run(
        ["bash", str(TRANSLATION_FILTER_JOB), "produce", "--branch", "zh-en"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert attempts.read_text(encoding="utf-8") == "2"
    assert "attempt 1/2 exited 87" in result.stderr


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


def test_job_wrappers_do_not_use_implicit_workflow_environment_switches() -> None:
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "jobs").rglob("*.sh"))
        if "maintenance" not in path.relative_to(ROOT).parts
    )

    assert "TRACEBACK_INTERVAL" not in source
    assert "COMMON_VOICE_LONGCAT_" not in source
    assert "QWEN_TTS_" not in source
    assert "WMT19_TRANSLATION_" not in source
    assert "WMT19_QWEN_SPEECH_LINEAGE" not in source


def test_speaker_grid_smoke_job_forwards_explicit_root(tmp_path: Path) -> None:
    environment, capture = _environment(tmp_path)
    root = tmp_path / "smoke"

    result = subprocess.run(
        ["bash", str(SPEAKER_GRID_SMOKE_JOB), "--root", str(root)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert capture.read_text(encoding="utf-8").splitlines()[-2:] == [
        "--root",
        str(root),
    ]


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


def test_waveform_job_owns_speaker_grid_defaults(tmp_path: Path) -> None:
    environment, capture = _environment(tmp_path)
    result = subprocess.run(
        ["bash", str(WAVEFORM_JOB)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--offset") + 1] == "0"
    assert arguments[arguments.index("--limit") + 1] == "10000"
    speakers = [
        arguments[index + 1]
        for index, argument in enumerate(arguments)
        if argument == "--speaker-id"
    ]
    assert speakers == ["vivian", "ryan"]
@pytest.mark.parametrize(
    ("job", "prefix"),
    [
        (SPEECH_JOB, ["zh-en"]),
        (TOKENIZER_JOB, ["bicodec"]),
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
            ["bicodec"],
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
    if job == TOKENIZER_JOB:
        branch_index = arguments.index("--branches")
        assert arguments[branch_index + 1 : branch_index + 3] == ["zh-en", "en-zh"]


@pytest.mark.parametrize(
    "job",
    (TOKENIZER_JOB, SPEECH_TOKENIZER_JOB),
)
def test_wmt19_tokenizer_job_usage_lists_dac(job: Path, tmp_path: Path) -> None:
    result = _run(job, [], tmp_path)

    assert result.returncode == 2
    assert "{bicodec|dac|glm4|longcat}" in result.stderr


def test_speaker_grid_dac_job_uses_one_sample_batches(tmp_path: Path) -> None:
    environment, capture = _environment(tmp_path)
    result = subprocess.run(
        ["bash", str(SPEAKER_GRID_DAC_JOB)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--tokenizer") + 1] == "dac"
    assert arguments[arguments.index("--batch-size") + 1] == "1"


@pytest.mark.parametrize(
    ("job", "arguments", "profile"),
    [
        (SPEAKER_GRID_SMOKE_JOB, [], "qwen_torch"),
        (WAVEFORM_JOB, [], "qwen_torch"),
        (SPEAKER_GRID_BPE_JOB, [], "bicodec"),
        (SPEAKER_GRID_BICODEC_JOB, [], "bicodec"),
        (SPEAKER_GRID_DAC_JOB, [], "dac"),
        (SPEAKER_GRID_GLM4_JOB, [], "glm4"),
        (SPEAKER_GRID_LONGCAT_JOB, [], "longcat"),
        (COMMON_VOICE_LONGCAT_JOB, [], "longcat"),
        (QWEN_TRANSLATION_JOB, ["zh-en"], "qwen_translation"),
        (TRANSLATION_PROBE_JOB, [], "qwen_translation"),
        (TRANSLATION_FILTER_JOB, ["status"], "translation_quality"),
        (SPEECH_AUDIT_JOB, ["status"], "speech_quality"),
        (SPEECH_TOKENIZER_JOB, ["zh-en", "bicodec"], "bicodec"),
        (SPEECH_TOKENIZER_JOB, ["zh-en", "dac"], "dac"),
        (TOKENIZER_JOB, ["dac"], "dac"),
        (TOKENIZER_JOB, ["glm4"], "glm4"),
        (SPEECH_JOB, ["zh-en"], "vllm_omni"),
        (SPEECH_JOB, ["zh-en", "--qwen-lineage", "cycle_v2"], "qwen_torch"),
        (SPEECH_PRODUCE_JOB, ["zh-en"], "moss_torch"),
        (SPEECH_PRODUCE_JOB, ["zh-en", "--provider", "qwen"], "vllm_omni"),
        (
            SPEECH_PRODUCE_JOB,
            ["zh-en", "--provider=qwen", "--qwen-lineage=cycle_v2"],
            "qwen_torch",
        ),
        (SPEECH_PRODUCE_JOB, ["zh-en", "--provider=moss"], "moss_torch"),
        (SPEECH_PRODUCE_JOB, ["zh-en", "--provider=spark"], "bicodec"),
    ],
)
def test_workflow_jobs_select_required_profile(
    job: Path,
    arguments: list[str],
    profile: str,
    tmp_path: Path,
) -> None:
    environment, _capture = _environment(tmp_path)
    capture = tmp_path / "profile.txt"
    environment["JOB_PROFILE_CAPTURE"] = str(capture)

    result = subprocess.run(
        ["bash", str(job), *arguments],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert capture.read_text(encoding="utf-8").strip() == profile


def test_workflow_job_rejects_conflicting_requested_profile(tmp_path: Path) -> None:
    environment, _capture = _environment(tmp_path)
    environment["WORKSPACE_PROFILE_ID"] = "qwen_torch"

    result = subprocess.run(
        ["bash", str(QWEN_TRANSLATION_JOB), "zh-en"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "conflicts with required profile qwen_translation" in result.stderr


@pytest.mark.parametrize("provider", ["cosyvoice2", "cosyvoice3"])
def test_translation_speech_producer_rejects_retired_cosyvoice(
    provider: str, tmp_path: Path
) -> None:
    result = _run(SPEECH_PRODUCE_JOB, ["zh-en", "--provider", provider], tmp_path)

    assert result.returncode == 2
    assert f"{provider} is retired" in result.stderr
