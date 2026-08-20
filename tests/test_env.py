from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from zhuyin import _locations, env
from zhuyin._locations import fudan, us


def _mock_existing_paths(
    monkeypatch: pytest.MonkeyPatch,
    paths: set[str],
) -> None:
    monkeypatch.setattr(Path, "exists", lambda path: str(path) in paths)


def _jobs_environment(**overrides: str) -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "LOCATION",
        "STATIC_HOME",
        "DYNAMIC_HOME",
        "WORKSPACE_CONDA_ENV",
        "WORKSPACE_ENV_INITIALIZED",
        "WORKSPACE_ENV_HOME",
        "WORKSPACE_LOCATION_EXPLICIT",
        "WORKSPACE_PYTHON",
        "WORKSPACE_PROFILE_ID",
        "WORKSPACE_ACTIVE_PROFILE_ID",
        "WORKSPACE_ACTIVE_RUNTIME_ID",
        "WORKSPACE_PROFILE_LOG",
        "WORKSPACE_SKIP_CONDA_ACTIVATE",
        "FUDAN_WORKSPACE_ENV_ROOT",
        "US_WORKSPACE_ENV_ROOT",
        "CONDA_DEFAULT_ENV",
        "CONDA_EXE",
        "HF_ENDPOINT",
    ):
        environment.pop(name, None)
    environment.update(overrides)
    return environment


def _run_jobs_env(
    environment: dict[str, str],
    *,
    sources: int = 1,
    output: str = (
        'printf "%s\\n" "$WORKSPACE_CONDA_ENV" "$WORKSPACE_ENV_HOME" '
        '"$WORKSPACE_PYTHON"'
    ),
) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).parents[1]
    command = "".join('source "$1"; ' for _ in range(sources)) + output
    return subprocess.run(
        ["bash", "-c", command, "workspace-env-test", str(root / "jobs" / "env.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _run_failing_jobs_env(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).parents[1]
    return subprocess.run(
        [
            "bash",
            "-c",
            (
                'if source "$1"; then exit 0; '
                'else status=$?; '
                'printf "initialized=%s\\n" "${WORKSPACE_ENV_INITIALIZED-unset}"; '
                'exit "$status"; fi'
            ),
            "workspace-env-test",
            str(root / "jobs" / "env.sh"),
        ],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_location_defaults_to_fudan_when_mnt_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    _mock_existing_paths(monkeypatch, {"/mnt"})

    assert env.location() is env.Location.FUDAN
    assert env.LOCATION_ENV not in os.environ


def test_location_uses_fudan_fallback_without_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    _mock_existing_paths(monkeypatch, set())

    assert env.location() is env.Location.FUDAN
    assert env.LOCATION_ENV not in os.environ


def test_location_detection_prefers_us_then_hz_then_fudan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    monkeypatch.setattr(
        env,
        "_MARKERS",
        (
            (Path("/us-marker"), env.Location.US),
            (Path("/hz-marker"), env.Location.HZ),
            (Path("/fudan-marker"), env.Location.FUDAN),
        ),
    )
    _mock_existing_paths(
        monkeypatch,
        {
            "/us-marker",
            "/hz-marker",
            "/fudan-marker",
        },
    )

    assert env.location() is env.Location.US


def test_fudan_location_profile_matches_location_file() -> None:
    assert env.Location.FUDAN.static_home == fudan.STATIC_HOME
    assert env.Location.FUDAN.dynamic_home == fudan.DYNAMIC_HOME


def test_fudan_defaults_are_shared_mnt_roots() -> None:
    assert Path("/mnt/pami202/zhuyin") == fudan.STATIC_HOME
    assert Path("/mnt/pami202/zhuyin/dynamic") == fudan.DYNAMIC_HOME
    assert fudan.CODE_HOME == fudan.DYNAMIC_HOME / "repos"
    assert (
        Path("/mnt/pami202/zhuyin/anydataset/cache/filters"),
        Path("/mnt/pami201/zhuyin/anydataset/cache/filters"),
    ) == fudan.FILTER_CACHE_ROOTS
    assert all(
        str(path).startswith("/mnt/")
        for path in (fudan.STATIC_HOME, fudan.DYNAMIC_HOME, fudan.CODE_HOME)
    )


@pytest.mark.parametrize(
    "item",
    [env.Location.FUDAN, env.Location.HZ, env.Location.US],
)
def test_location_accepts_known_values(
    monkeypatch: pytest.MonkeyPatch,
    item: env.Location,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, item.value)

    assert env.location() is item


def test_location_rejects_empty_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, "")

    with pytest.raises(ValueError, match=env.LOCATION_ENV):
        env.location()


def test_location_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, "unknown")

    with pytest.raises(ValueError, match=env.LOCATION_ENV):
        env.location()


def test_static_home_uses_fudan_default_without_mutating_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    monkeypatch.delenv(env.STATIC_HOME_ENV, raising=False)
    _mock_existing_paths(monkeypatch, set())

    with pytest.warns(RuntimeWarning, match=env.STATIC_HOME_ENV):
        assert env.static_home() == fudan.STATIC_HOME

    assert env.STATIC_HOME_ENV not in os.environ


def test_dynamic_home_uses_fudan_default_without_mutating_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    monkeypatch.delenv(env.DYNAMIC_HOME_ENV, raising=False)
    _mock_existing_paths(monkeypatch, {"/mnt"})

    with pytest.warns(RuntimeWarning, match=env.DYNAMIC_HOME_ENV):
        assert env.dynamic_home() == fudan.DYNAMIC_HOME

    assert env.DYNAMIC_HOME_ENV not in os.environ


def test_explicit_homes_override_fudan_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/custom/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/custom/dynamic")

    assert env.static_home() == Path("/custom/static")
    assert env.dynamic_home() == Path("/custom/dynamic")


@pytest.mark.parametrize("item", [env.Location.HZ])
def test_explicit_homes_allow_unimplemented_locations(
    monkeypatch: pytest.MonkeyPatch,
    item: env.Location,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, item.value)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/custom/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/custom/dynamic")

    assert env.static_home() == Path("/custom/static")
    assert env.dynamic_home() == Path("/custom/dynamic")


@pytest.mark.parametrize("item", [env.Location.HZ])
def test_context_accepts_explicit_homes_for_unimplemented_locations(
    item: env.Location,
) -> None:
    with env.context(
        LOCATION=item.value,
        STATIC_HOME="/custom/static",
        DYNAMIC_HOME="/custom/dynamic",
    ):
        assert env.location() is item
        assert env.static_home() == Path("/custom/static")
        assert env.dynamic_home() == Path("/custom/dynamic")


@pytest.mark.parametrize("item", [env.Location.HZ])
def test_unimplemented_locations_require_explicit_homes(
    monkeypatch: pytest.MonkeyPatch,
    item: env.Location,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, item.value)
    monkeypatch.delenv(env.STATIC_HOME_ENV, raising=False)
    monkeypatch.delenv(env.DYNAMIC_HOME_ENV, raising=False)

    with pytest.raises(NotImplementedError, match=item.value):
        env.static_home()
    with pytest.raises(NotImplementedError, match=item.value):
        env.dynamic_home()


@pytest.mark.parametrize("item", [env.Location.HZ])
def test_location_properties_raise_for_unimplemented_defaults(item: env.Location) -> None:
    with pytest.raises(NotImplementedError, match=item.value):
        _ = item.static_home
    with pytest.raises(NotImplementedError, match=item.value):
        _ = item.dynamic_home


@pytest.mark.parametrize("name", ["hz"])
def test_location_profile_raises_for_unimplemented_locations(name: str) -> None:
    with pytest.raises(NotImplementedError, match="Hangzhou"):
        _locations.profile(name)


def test_location_registry_only_returns_implemented_profiles() -> None:
    profiles = _locations.implemented_profiles()

    assert tuple(profiles) == (env.Location.FUDAN.value, env.Location.US.value)
    assert profiles[env.Location.FUDAN.value] == {
        "static_home": fudan.STATIC_HOME,
        "dynamic_home": fudan.DYNAMIC_HOME,
        "filter_cache_roots": fudan.FILTER_CACHE_ROOTS,
    }
    assert profiles[env.Location.US.value] == {
        "static_home": us.STATIC_HOME,
        "dynamic_home": us.DYNAMIC_HOME,
        "filter_cache_roots": us.FILTER_CACHE_ROOTS,
    }


def test_filter_cache_roots_use_fudan_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.delenv(env.STATIC_HOME_ENV, raising=False)
    monkeypatch.delenv("ANYDATASET_HOME", raising=False)

    assert env.filter_cache_roots() == fudan.FILTER_CACHE_ROOTS


def test_filter_cache_roots_replace_location_roots_for_explicit_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.setenv("ANYDATASET_HOME", "/custom/anydataset")

    assert env.filter_cache_roots() == (Path("/custom/anydataset/cache/filters"),)


def test_location_markers_only_include_implemented_markers() -> None:
    assert _locations.markers() == (
        (us.MARKER, env.Location.US.value),
        (fudan.MARKER, env.Location.FUDAN.value),
    )


def test_location_marker_registry_uses_detection_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = {
        "fudan": SimpleNamespace(markers=lambda: (Path("/fudan-marker"),)),
        "hz": SimpleNamespace(markers=lambda: (Path("/hz-marker"),)),
        "us": SimpleNamespace(markers=lambda: (Path("/us-marker"),)),
    }
    monkeypatch.setattr(_locations, "_module", lambda name: modules[name])

    assert _locations.markers() == (
        (Path("/us-marker"), env.Location.US.value),
        (Path("/hz-marker"), env.Location.HZ.value),
        (Path("/fudan-marker"), env.Location.FUDAN.value),
    )


def test_train_home_uses_dynamic_train_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/custom/dynamic")

    assert env.train_home() == Path("/custom/dynamic/train")
    assert env.train_home("speech-to-speech") == Path(
        "/custom/dynamic/train/speech-to-speech"
    )


def test_train_home_rejects_escaping_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/custom/dynamic")

    for project in ("", ".", "/tmp/run", "../run", "project/../run"):
        with pytest.raises(ValueError, match="project"):
            env.train_home(project)


def test_homes_reject_empty_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env.STATIC_HOME_ENV, "")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "")

    with pytest.raises(ValueError, match=env.STATIC_HOME_ENV):
        env.static_home()
    with pytest.raises(ValueError, match=env.DYNAMIC_HOME_ENV):
        env.dynamic_home()


def test_context_applies_fudan_default_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(env.LOCATION_ENV, raising=False)
    monkeypatch.delenv(env.STATIC_HOME_ENV, raising=False)
    monkeypatch.delenv(env.DYNAMIC_HOME_ENV, raising=False)
    _mock_existing_paths(monkeypatch, set())

    with pytest.warns(RuntimeWarning), env.context():
        assert env.location() is env.Location.FUDAN
        assert env.static_home() == fudan.STATIC_HOME
        assert env.dynamic_home() == fudan.DYNAMIC_HOME
        assert env.datasets_home() == fudan.STATIC_HOME / "datasets"

    assert env.LOCATION_ENV not in os.environ
    assert env.STATIC_HOME_ENV not in os.environ
    assert env.DYNAMIC_HOME_ENV not in os.environ


def test_context_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/old/static")

    with env.context(
        LOCATION=env.Location.FUDAN.value,
        STATIC_HOME="/data/static",
        DYNAMIC_HOME="/data/dynamic",
    ):
        assert env.static_home() == Path("/data/static")
        assert os.environ[env.LOCATION_ENV] == env.Location.FUDAN.value
        assert os.environ[env.STATIC_HOME_ENV] == "/data/static"
        assert os.environ[env.DYNAMIC_HOME_ENV] == "/data/dynamic"

    assert os.environ[env.STATIC_HOME_ENV] == "/old/static"
    assert env.LOCATION_ENV not in os.environ
    assert env.DYNAMIC_HOME_ENV not in os.environ


def test_context_applies_workspace_environment_and_unsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/data/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/data/dynamic")

    with env.context():
        assert env.static_home() == Path("/data/static")
        assert os.environ[env.LOCATION_ENV] == env.Location.FUDAN.value
        assert os.environ[env.STATIC_HOME_ENV] == "/data/static"
        assert os.environ[env.DYNAMIC_HOME_ENV] == "/data/dynamic"

    assert os.environ[env.STATIC_HOME_ENV] == "/data/static"
    assert os.environ[env.DYNAMIC_HOME_ENV] == "/data/dynamic"


def test_context_none_override_re_resolves_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/old/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/old/dynamic")

    with (
        pytest.warns(RuntimeWarning, match=env.STATIC_HOME_ENV),
        env.context(STATIC_HOME=None, CUSTOM_ENV="value"),
    ):
        assert env.static_home() == fudan.STATIC_HOME
        assert os.environ[env.STATIC_HOME_ENV] == str(fudan.STATIC_HOME)
        assert os.environ["CUSTOM_ENV"] == "value"

    assert os.environ[env.STATIC_HOME_ENV] == "/old/static"
    assert os.environ[env.DYNAMIC_HOME_ENV] == "/old/dynamic"
    assert "CUSTOM_ENV" not in os.environ


def test_context_applies_non_workspace_overrides() -> None:
    with env.context(
        LOCATION=env.Location.FUDAN.value,
        STATIC_HOME="/data/static",
        DYNAMIC_HOME="/data/dynamic",
        HF_HOME="/custom/hf",
        CUSTOM_ENV="/custom/value",
    ):
        assert env.static_home() == Path("/data/static")
        assert env.dynamic_home() == Path("/data/dynamic")
        assert os.environ["HF_HOME"] == "/custom/hf"
        assert os.environ["CUSTOM_ENV"] == "/custom/value"

    assert env.STATIC_HOME_ENV not in os.environ
    assert "HF_HOME" not in os.environ
    assert "CUSTOM_ENV" not in os.environ


def test_context_rejects_empty_non_workspace_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env.LOCATION_ENV, env.Location.FUDAN.value)
    monkeypatch.setenv(env.STATIC_HOME_ENV, "/data/static")
    monkeypatch.setenv(env.DYNAMIC_HOME_ENV, "/data/dynamic")

    with pytest.raises(ValueError, match="CUSTOM_ENV"), env.context(CUSTOM_ENV=""):
        pass


def test_jobs_env_excludes_downstream_project_and_device_defaults() -> None:
    jobs = Path(__file__).parents[1] / "jobs"
    source = (jobs / "env.sh").read_text()
    profile = (jobs / "_locations" / "fudan.sh").read_text()

    assert "SPEECH_TO_SPEECH" not in source
    assert "CUDA_VISIBLE_DEVICES" not in source
    assert "CUDA_VISIBLE_DEVICES" not in profile
    assert "HF_HOME" in source
    assert "DYNAMIC_HOME" in source
    assert "export WORKSPACE_LOCATION_EXPLICIT" not in source
    assert "/home/zhuyin" not in source


def test_jobs_env_delegates_fudan_details_to_location_profile() -> None:
    jobs = Path(__file__).parents[1] / "jobs"
    source = (jobs / "env.sh").read_text()
    profile = (jobs / "_locations" / "fudan.sh").read_text()

    assert 'WORKSPACE_ENV_HOME="${DYNAMIC_HOME}/envs/${WORKSPACE_CONDA_ENV}"' in source
    assert 'export HF_HOME="${HF_HOME:-${STATIC_HOME}/huggingface}"' in source
    assert 'export ANYDATASET_HOME="${ANYDATASET_HOME:-${STATIC_HOME}/anydataset}"' in source
    assert 'export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${WORKSPACE_ENV_HOME}/anytrain}"' in source
    assert 'export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ENV_HOME}/torch}"' in source
    for detail in (
        "/mnt/pami202/zhuyin/dynamic/envs",
        "https://hf-mirror.com",
        "Fudan jobs without WORKSPACE_PROFILE_ID require",
    ):
        assert detail not in source
        assert detail in profile
    assert "QWEN_TTS_SPEAKER_GRID" not in source
    assert "QWEN_TTS_SPEAKER_GRID" not in profile


def test_jobs_env_resolves_location_before_conda_activation() -> None:
    jobs = Path(__file__).parents[1] / "jobs"
    source = (jobs / "env.sh").read_text()
    location = (jobs / "location.sh").read_text()

    assert source.index('export LOCATION="${LOCATION:-') < source.index(
        "workspace_conda_activate\n"
    )
    assert "workspace_location_detect" in location
    assert "WORKSPACE_PYTHON" not in location


def test_jobs_env_resolves_fudan_profile_runtime_before_conda_activation(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[1]
    env_root = tmp_path / "envs"
    prefix = env_root / "py312-cu129-qwen-translation" / "conda"
    (prefix / "conda-meta").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.parent.mkdir()
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    index = env_root / "by-profile"
    index.mkdir()
    (index / "qwen_translation").symlink_to(prefix, target_is_directory=True)
    conda = tmp_path / "conda"
    conda.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == \"shell.bash hook\" ]]; then\n"
        "  printf '%s\\n' 'conda() { if [[ \"$1\" == activate ]]; then export CONDA_DEFAULT_ENV=\"$2\"; fi; }'\n"
        "fi\n",
        encoding="utf-8",
    )
    conda.chmod(0o755)

    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_PROFILE_ID="qwen_translation",
            FUDAN_WORKSPACE_ENV_ROOT=str(env_root),
            CONDA_EXE=str(conda),
        )
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(prefix),
        str(prefix.parent),
        str(python),
    ]


def test_jobs_env_uses_verified_fudan_python_when_conda_cli_is_unavailable(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[1]
    env_root = tmp_path / "envs"
    prefix = env_root / "py312-cu129-qwen-translation" / "conda"
    (prefix / "conda-meta").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.parent.mkdir()
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    index = env_root / "by-profile"
    index.mkdir()
    (index / "qwen_translation").symlink_to(prefix, target_is_directory=True)

    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_PROFILE_ID="qwen_translation",
            FUDAN_WORKSPACE_ENV_ROOT=str(env_root),
            PATH="/usr/bin:/bin",
        ),
        output=(
            'printf "%s\n" "$WORKSPACE_SKIP_CONDA_ACTIVATE" '
            '"$WORKSPACE_ENV_HOME" "$WORKSPACE_PYTHON"'
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "1",
        str(prefix.parent),
        str(python),
    ]


def test_jobs_env_fails_before_conda_when_fudan_profile_index_is_missing(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[1]
    result = _run_failing_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_PROFILE_ID="qwen_translation",
            FUDAN_WORKSPACE_ENV_ROOT=str(tmp_path / "envs"),
        )
    )

    assert result.returncode == 2
    assert "runtime index entry must be a symlink" in result.stderr
    assert result.stdout.strip() == "initialized=unset"


def test_jobs_env_resolves_fudan_profile_venv_before_conda_activation(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[1]
    env_root = tmp_path / "envs"
    prefix = env_root / "py312-cu129-speech-quality" / "venv"
    prefix.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /shared/python\n", encoding="utf-8")
    python = prefix / "bin" / "python"
    python.parent.mkdir()
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    index = env_root / "by-profile"
    index.mkdir()
    (index / "speech_quality").symlink_to(prefix, target_is_directory=True)

    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_PROFILE_ID="speech_quality",
            FUDAN_WORKSPACE_ENV_ROOT=str(env_root),
        ),
        output=(
            'printf "%s\\n" "$WORKSPACE_SKIP_CONDA_ACTIVATE" '
            '"$WORKSPACE_ENV_HOME" "$WORKSPACE_PYTHON" "${PATH%%:*}"'
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "1",
        str(prefix.parent),
        str(python),
        str(python.parent),
    ]


def test_jobs_env_validates_explicit_profile_with_the_active_python() -> None:
    source = (Path(__file__).parents[1] / "jobs" / "env.sh").read_text()

    assert '"$WORKSPACE_PYTHON" \\' in source
    assert '"$WORKSPACE_ROOT/environments/_common/activate.py" \\' in source
    assert '"$WORKSPACE_PROFILE_ID"' in source


def test_jobs_env_resolves_us_profile_venv_before_conda_activation(
    tmp_path: Path,
) -> None:
    env_root = tmp_path / "envs"
    prefix = env_root / "py312-cu129-speech-quality" / "venv"
    prefix.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /shared/python\n", encoding="utf-8")
    python = prefix / "bin" / "python"
    python.parent.mkdir()
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    index = env_root / "by-profile"
    index.mkdir()
    (index / "speech_quality").symlink_to(prefix, target_is_directory=True)

    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="us",
            STATIC_HOME=str(tmp_path / "static"),
            DYNAMIC_HOME=str(tmp_path / "dynamic"),
            WORKSPACE_PROFILE_ID="speech_quality",
            US_WORKSPACE_ENV_ROOT=str(env_root),
        ),
        output=(
            'printf "%s\\n" "$WORKSPACE_SKIP_CONDA_ACTIVATE" '
            '"$WORKSPACE_ENV_HOME" "$WORKSPACE_PYTHON"'
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "1",
        str(prefix),
        str(python),
    ]


def test_jobs_env_uses_canonical_us_torch_runtime_default() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="us",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=sys.executable,
        )
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "/private/tmp/workspace-dynamic/envs/py312-cu129-torch/conda",
        str(Path(sys.executable).parent.parent),
        sys.executable,
    ]


def test_jobs_env_keeps_local_runtime_for_implicit_fudan_fallback() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=sys.executable,
        )
    )

    assert result.returncode == 0, result.stderr
    assert "Fudan WORKSPACE_ROOT should be a shared /mnt checkout" not in result.stderr
    assert result.stdout.splitlines() == [
        "py312",
        "/private/tmp/workspace-dynamic/envs/py312",
        sys.executable,
    ]


def test_jobs_env_exports_fudan_mirror_default_from_profile() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=sys.executable,
        ),
        output='printf "%s\\n" "$HF_ENDPOINT"',
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "https://hf-mirror.com"


def test_jobs_env_fails_fast_when_profile_manifest_is_missing(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then\n"
        "  printf 'initialized=%s\\n' \"${WORKSPACE_ENV_INITIALIZED-unset}\"\n"
        "  echo 'WORKSPACE_PROFILE_ID=qwen_translation requires verified manifest' >&2\n"
        "  exit 1\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)

    result = _run_failing_jobs_env(
        _jobs_environment(
            LOCATION="us",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=str(python),
            WORKSPACE_PROFILE_ID="qwen_translation",
        )
    )

    assert result.returncode == 1
    assert "requires verified manifest" in result.stderr
    assert result.stdout.strip() == "initialized=unset"


def test_jobs_env_uses_profile_activator_before_marking_initialized(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[1]
    log = tmp_path / "profiles.log"
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then\n"
        "  printf '%s\\n' \"$2\" >> \"$WORKSPACE_PROFILE_LOG\"\n"
        "  exit 0\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)

    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="us",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=str(python),
            WORKSPACE_PROFILE_ID="translation_quality",
            WORKSPACE_PROFILE_LOG=str(log),
        ),
        output='printf "%s\\n" "$WORKSPACE_ENV_INITIALIZED" "$WORKSPACE_ACTIVE_PROFILE_ID"',
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["1", "translation_quality"]
    assert log.read_text(encoding="utf-8").splitlines() == ["translation_quality"]


def test_jobs_env_allows_switching_profiles_in_the_active_runtime(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    result = _run_jobs_env(
        _jobs_environment(
            WORKSPACE_ROOT=str(root),
            WORKSPACE_ENV_INITIALIZED="1",
            WORKSPACE_PROFILE_ID="qwen_translation",
            WORKSPACE_ACTIVE_PROFILE_ID="speech_quality",
            WORKSPACE_PYTHON=str(python),
        ),
        output='printf "%s\n" "$WORKSPACE_ACTIVE_PROFILE_ID" "$WORKSPACE_ACTIVE_RUNTIME_ID"',
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["qwen_translation", "torch_cuda129"]


def test_jobs_env_rejects_requested_profile_from_a_different_runtime() -> None:
    root = Path(__file__).parents[1]
    result = _run_failing_jobs_env(
        _jobs_environment(
            WORKSPACE_ROOT=str(root),
            WORKSPACE_ENV_INITIALIZED="1",
            WORKSPACE_PROFILE_ID="qwen_translation",
            WORKSPACE_ACTIVE_PROFILE_ID="translation_quality",
            WORKSPACE_ACTIVE_RUNTIME_ID="translation_quality_cuda129",
            WORKSPACE_PYTHON=sys.executable,
        )
    )

    assert result.returncode == 2
    assert "conflicts with active runtime translation_quality_cuda129" in result.stderr


def test_jobs_env_binds_profile_after_unprofiled_initialization(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    log = tmp_path / "profiles.log"
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == */environments/_common/activate.py ]]; then\n"
        "  printf '%s\\n' \"$2\" >> \"$WORKSPACE_PROFILE_LOG\"\n"
        "  exit 0\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    result = _run_jobs_env(
        _jobs_environment(
            WORKSPACE_ROOT=str(root),
            WORKSPACE_ENV_INITIALIZED="1",
            WORKSPACE_PYTHON=str(python),
            WORKSPACE_PROFILE_ID="qwen_translation",
            WORKSPACE_PROFILE_LOG=str(log),
        ),
        output='printf "%s\\n" "$WORKSPACE_ACTIVE_PROFILE_ID"',
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "qwen_translation"
    assert log.read_text(encoding="utf-8").splitlines() == ["qwen_translation"]


def test_jobs_env_preserves_implicit_location_across_repeated_source() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_SKIP_CONDA_ACTIVATE="1",
            WORKSPACE_PYTHON=sys.executable,
        ),
        sources=2,
    )

    assert result.returncode == 0, result.stderr
    assert "Fudan WORKSPACE_ROOT should be a shared /mnt checkout" not in result.stderr
    assert result.stdout.splitlines() == [
        "py312",
        "/private/tmp/workspace-dynamic/envs/py312",
        sys.executable,
    ]


def test_jobs_env_requires_explicit_shared_fudan_runtime_without_profile() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/private/tmp/workspace-static",
            DYNAMIC_HOME="/private/tmp/workspace-dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
        )
    )

    assert result.returncode == 2
    assert "Fudan jobs without WORKSPACE_PROFILE_ID require WORKSPACE_CONDA_ENV" in result.stderr


def test_jobs_env_requires_shared_runtime_for_implicit_mnt_home() -> None:
    root = Path(__file__).parents[1]
    result = _run_jobs_env(
        _jobs_environment(
            STATIC_HOME="/mnt/shared/static",
            DYNAMIC_HOME="/mnt/shared/dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
        )
    )

    assert result.returncode == 2
    assert "Fudan jobs without WORKSPACE_PROFILE_ID require WORKSPACE_CONDA_ENV" in result.stderr


def test_jobs_env_rejects_host_local_python_for_shared_conda_runtime() -> None:
    root = Path(__file__).parents[1]
    prefix = "/mnt/shared/dynamic/envs/py312-cu129/conda"
    result = _run_jobs_env(
        _jobs_environment(
            LOCATION="fudan",
            STATIC_HOME="/mnt/shared/static",
            DYNAMIC_HOME="/mnt/shared/dynamic",
            WORKSPACE_ROOT=str(root),
            REPOS_ROOT=str(root.parent),
            WORKSPACE_CONDA_ENV=prefix,
            WORKSPACE_PYTHON=sys.executable,
        )
    )

    assert result.returncode == 2
    assert f"Fudan WORKSPACE_PYTHON must use the selected shared Conda prefix: {prefix}/bin/python" in result.stderr
