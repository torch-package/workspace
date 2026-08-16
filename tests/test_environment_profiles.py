from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ROOT / "environments"
REQUIRED_PROFILES = {
    "bicodec",
    "s2s_bicodec",
    "longcat",
    "glm4",
    "qwen_translation",
    "translation_quality",
    "qwen_torch",
    "moss_torch",
    "cosyvoice_vllm",
    "vllm_omni",
    "moss_vllm_omni",
    "speech_quality",
    "stable_codec",
}


def _registry() -> dict[str, Any]:
    with (ENVIRONMENTS / "environments.toml").open("rb") as handle:
        return cast(dict[str, Any], tomllib.load(handle))


def _registry_module() -> ModuleType:
    path = ENVIRONMENTS / "_common" / "registry.py"
    spec = importlib.util.spec_from_file_location("workspace_environment_registry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = ENVIRONMENTS / "_common" / "verify.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("workspace_environment_verify", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _activate_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = ENVIRONMENTS / "_common" / "activate.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("workspace_environment_activate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_environment_registry_has_required_profiles_and_contract_fields() -> None:
    payload = _registry()
    assert payload["schema"] == 1
    profiles = payload["profiles"]
    ids = [profile["id"] for profile in profiles]
    assert len(ids) == len(set(ids))
    assert set(ids) == REQUIRED_PROFILES

    for profile in profiles:
        assert profile["status"] in {"production", "probe", "legacy"}
        assert profile["scope"] in {"producer", "training", "sidecar"}
        assert profile["kind"] in {"workspace", "sidecar"}
        for field in (
            "python",
            "cuda",
            "torch",
            "torchaudio",
            "torchcodec",
            "transformers",
            "torch_index",
        ):
            assert isinstance(profile[field], str)
        for field in (
            "anytrain_extras",
            "conda_requirements",
            "requirements",
            "external_sources",
            "incompatible",
            "source_trees",
        ):
            assert isinstance(profile[field], list)
        assert (ENVIRONMENTS / profile["installer"]).is_file()
        assert (ENVIRONMENTS / profile["verifier"]).is_file()
        readme = ENVIRONMENTS / "profiles" / profile["id"] / "README.md"
        assert readme.is_file()
        documentation = readme.read_text()
        if profile["status"] == "legacy":
            assert "not a supported installer" in documentation
        else:
            assert f"environments/profiles/{profile['id']}/install.sh" in documentation
            assert "/absolute/path/to/python" in documentation


def test_registry_loader_validates_cross_profile_references() -> None:
    profiles = cast(Any, _registry_module()).load_profiles()
    assert set(profiles) == REQUIRED_PROFILES
    for profile_id, profile in profiles.items():
        for other in profile["incompatible"]:
            assert profile_id in profiles[other]["incompatible"]


def test_workspace_huggingface_dependencies_do_not_enable_audio_extra() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        dependencies = tomllib.load(handle)["project"]["dependencies"]

    assert "anydataset" in dependencies
    assert "datasets>=2" in dependencies
    assert "huggingface-hub>=0.20" in dependencies
    assert all("anydataset[" not in requirement for requirement in dependencies)
    assert all("datasets[audio]" not in requirement for requirement in dependencies)
    assert all(not requirement.startswith("torchcodec") for requirement in dependencies)


def test_registry_builds_complete_package_requirements() -> None:
    registry = cast(Any, _registry_module())
    profiles = registry.load_profiles()

    assert registry.package_requirements(
        profiles["qwen_torch"], registry.PYTORCH_FIELDS
    ) == ["torch==2.9.0+cu129", "torchaudio==2.9.0+cu129"]
    assert registry.package_requirements(
        profiles["moss_torch"], registry.PYTORCH_FIELDS
    ) == ["torch==2.9.0+cu129", "torchaudio==2.9.0+cu129"]
    assert registry.package_requirements(
        profiles["moss_torch"], registry.RUNTIME_FIELDS
    ) == [
        "torchcodec>=0.8,<0.9",
        "transformers==5.0.0",
    ]
    assert registry.package_requirements(
        profiles["vllm_omni"], ("transformers",)
    ) == ["transformers==5.15.0"]
    assert registry.package_requirements(
        profiles["vllm_omni"], registry.RUNTIME_FIELDS
    ) == [
        "torchcodec>=0.15,<0.16",
        "transformers==5.15.0",
    ]
    assert registry.package_requirements(profiles["qwen_torch"])[-1] == (
        "qwen-tts @ git+https://github.com/QwenLM/Qwen3-TTS.git@"
        "022e286b98fbec7e1e916cb940cdf532cd9f488e"
    )
    assert registry.package_requirements(profiles["cosyvoice_vllm"])[-2:] == [
        "vllm==0.11.0",
        "onnxruntime-gpu==1.20.2",
    ]


def test_conflicting_tts_closures_are_explicit() -> None:
    profiles = {profile["id"]: profile for profile in _registry()["profiles"]}
    assert profiles["qwen_torch"]["transformers"] == "==4.57.3"
    assert "vllm_omni" in profiles["qwen_torch"]["incompatible"]
    assert profiles["vllm_omni"]["transformers"] == "==5.15.0"
    assert "qwen_torch" in profiles["vllm_omni"]["incompatible"]
    assert profiles["cosyvoice_vllm"]["external_sources"] == [
        "cosyvoice@074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "vllm==0.11.0",
        "onnxruntime-gpu==1.20.2",
    ]
    assert profiles["bicodec"]["torch"] == "==2.5.1+cu124"
    assert profiles["bicodec"]["transformers"] == "==4.51.3"
    assert profiles["bicodec"]["scope"] == "producer"
    assert "s2s_bicodec" in profiles["bicodec"]["incompatible"]
    assert profiles["s2s_bicodec"]["torch"] == "==2.9.0+cu129"
    assert profiles["s2s_bicodec"]["transformers"] == "==4.57.3"
    assert profiles["s2s_bicodec"]["scope"] == "training"
    assert "bicodec" in profiles["s2s_bicodec"]["incompatible"]
    assert "hydra-core>=1.3,<1.4" in profiles["s2s_bicodec"]["requirements"]
    assert profiles["qwen_torch"]["requirements"] == [
        "flash-attn==2.8.3",
        "qwen-tts @ git+https://github.com/QwenLM/Qwen3-TTS.git@"
        "022e286b98fbec7e1e916cb940cdf532cd9f488e"
    ]


def test_workflow_profiles_use_workspace_runtimes() -> None:
    profiles = {profile["id"]: profile for profile in _registry()["profiles"]}

    assert profiles["qwen_translation"]["kind"] == "workspace"
    assert profiles["qwen_translation"]["anytrain_extras"] == ["translation"]
    assert profiles["qwen_translation"]["requirements"] == ["accelerate==1.12.0"]
    assert profiles["translation_quality"]["kind"] == "workspace"
    assert profiles["translation_quality"]["requirements"] == [
        "bicleaner-ai==3.6",
        "tensorflow==2.20.0",
        "tf-keras==2.20.1",
    ]
    assert profiles["glm4"]["kind"] == "workspace"
    assert profiles["speech_quality"]["kind"] == "workspace"
    assert profiles["speech_quality"]["torchcodec"] == ">=0.8,<0.9"


def test_torchcodec_profiles_pin_ffmpeg() -> None:
    profiles = {profile["id"]: profile for profile in _registry()["profiles"]}

    for profile_id in ("longcat", "moss_torch", "speech_quality"):
        assert profiles[profile_id]["torchcodec"] == ">=0.8,<0.9"
        assert profiles[profile_id]["conda_requirements"] == ["ffmpeg==6.1.1"]
    for profile_id in ("vllm_omni", "moss_vllm_omni"):
        assert profiles[profile_id]["torchcodec"] == ">=0.15,<0.16"
        assert profiles[profile_id]["conda_requirements"] == ["ffmpeg==6.1.1"]


def test_nonproduction_profiles_expose_their_blocker() -> None:
    profiles = {profile["id"]: profile for profile in _registry()["profiles"]}
    assert profiles["moss_vllm_omni"]["status"] == "probe"
    assert profiles["moss_vllm_omni"]["anytrain_extras"] == ["tts-vllm-omni"]
    assert "1600/1606" in profiles["moss_vllm_omni"]["blocker"]
    assert profiles["stable_codec"]["status"] == "legacy"
    assert profiles["stable_codec"]["python"] == ">=3.9,<3.10"
    assert profiles["stable_codec"]["kind"] == "sidecar"


def test_installers_delegate_to_common_layer_and_never_use_no_deps() -> None:
    common = (ENVIRONMENTS / "_common" / "install.sh").read_text()
    assert "LOCATION" not in common
    assert "pip check" in common
    assert "--no-deps" not in common
    for profile in REQUIRED_PROFILES:
        script = ENVIRONMENTS / "profiles" / profile / "install.sh"
        text = script.read_text()
        assert text.startswith("#!/usr/bin/env bash\nset -euo pipefail")
        assert "--no-deps" not in text
        assert "jobs/" not in text
        subprocess.run(["bash", "-n", str(script)], check=True)
    subprocess.run(["bash", "-n", str(ENVIRONMENTS / "_common" / "install.sh")], check=True)


def test_cosyvoice_installer_preserves_profile_runtime_and_source_import() -> None:
    script = (ENVIRONMENTS / "profiles" / "cosyvoice_vllm" / "install.sh").read_text()
    assert "requirements.txt" in script
    assert "filtered_requirements" in script
    assert "workspace_cosyvoice.pth" in script
    assert "WORKSPACE_PROFILE_TORCH" not in script
    assert "WORKSPACE_PROFILE_TRANSFORMERS" not in script
    profile = next(
        profile for profile in _registry()["profiles"] if profile["id"] == "cosyvoice_vllm"
    )
    assert "vllm==0.11.0" in profile["requirements"]
    assert "onnxruntime-gpu==1.20.2" in profile["requirements"]
    assert profile["source_trees"] == [
        {
            "environment": "COSYVOICE_SOURCE_ROOT",
            "marker": "cosyvoice/cli/cosyvoice.py",
            "revision": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
            "submodules": [
                {
                    "path": "third_party/Matcha-TTS",
                    "marker": "matcha",
                    "revision": "dd9105b34bf2be2230f4aa1e4769fb586a3c824e",
                }
            ],
        }
    ]


def test_common_installer_owns_registry_runtime_versions() -> None:
    script = (ENVIRONMENTS / "_common" / "install.sh").read_text()
    assert "pytorch_requirements" in script
    assert "runtime_requirements" in script
    assert "package_requirements" in script
    assert "torch_index" in script
    assert "PIP_CONSTRAINT" in script
    for field in ("TORCH", "TORCHAUDIO", "TORCHCODEC", "TRANSFORMERS"):
        assert f"WORKSPACE_PROFILE_{field}" not in script


def test_registry_empty_package_group_stays_empty() -> None:
    registry = cast(Any, _registry_module())
    profile = registry.load_profiles()["longcat"]

    assert registry.package_requirements(profile, ("transformers",)) == []


@pytest.mark.parametrize(
    ("profile_id", "expected", "unexpected"),
    (
        (
            "qwen_torch",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "transformers==4.57.3",
                "flash-attn==2.8.3",
            },
            {"torchcodec>=0.8,<0.9"},
        ),
        (
            "s2s_bicodec",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "transformers==4.57.3",
                "flash-attn==2.8.3",
                "hydra-core>=1.3,<1.4",
                "peft>=0.17.1,<0.21",
                "psutil>=5.9",
                "tensorboard>=2.14",
            },
            {"torchcodec>=0.8,<0.9"},
        ),
        (
            "moss_torch",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==5.0.0",
            },
            set(),
        ),
        (
            "qwen_translation",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "transformers==4.57.3",
                "accelerate==1.12.0",
            },
            {"torchcodec>=0.8,<0.9"},
        ),
        (
            "translation_quality",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "transformers==4.57.3",
                "bicleaner-ai==3.6",
                "tensorflow==2.20.0",
                "tf-keras==2.20.1",
            },
            {"torchcodec>=0.8,<0.9"},
        ),
        (
            "speech_quality",
            {
                "torch==2.9.0+cu129",
                "torchaudio==2.9.0+cu129",
                "torchcodec>=0.8,<0.9",
                "openai-whisper==20250625",
            },
            set(),
        ),
    ),
)
def test_common_installer_passes_complete_registry_requirements_to_pip(
    tmp_path: Path,
    profile_id: str,
    expected: set[str],
    unexpected: set[str],
) -> None:
    log = tmp_path / "pip.jsonl"
    prefix = tmp_path / "prefix"
    (prefix / "conda-meta").mkdir(parents=True)
    conda = tmp_path / "conda"
    conda.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    conda.chmod(0o755)
    target = tmp_path / "python"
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
        "    requirements = []\n"
        "    for index, argument in enumerate(args[:-1]):\n"
        "        if argument == '-r':\n"
        "            requirements.extend(Path(args[index + 1]).read_text().splitlines())\n"
        "    constraint = os.environ.get('PIP_CONSTRAINT')\n"
        "    explicit = args[args.index('-c') + 1] if '-c' in args else None\n"
        "    constraint_path = explicit or constraint\n"
        "    constraints = Path(constraint_path).read_text().splitlines() if constraint_path else []\n"
        "    with Path(os.environ['FAKE_PIP_LOG']).open('a') as handle:\n"
        "        handle.write(json.dumps({'args': args[2:], 'requirements': requirements, "
        "'constraint': constraint, 'explicit_constraint': explicit, "
        "'constraints': constraints}) + '\\n')\n"
        "    raise SystemExit(0)\n"
        "if args and Path(args[0]).name == 'verify.py':\n"
        "    raise SystemExit(0)\n"
        "real = os.environ['FAKE_REAL_PYTHON']\n"
        "os.execv(real, [real, *args])\n"
    )
    target.chmod(0o755)
    environment = {
        **os.environ,
        "FAKE_PIP_LOG": str(log),
        "FAKE_REAL_PYTHON": sys.executable,
        "FAKE_TARGET_PREFIX": str(prefix),
        "WORKSPACE_CONDA_EXE": str(conda),
    }

    subprocess.run(
        [str(ENVIRONMENTS / "_common" / "install.sh"), profile_id, str(target)],
        check=True,
        env=environment,
    )

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    installed = {
        requirement
        for call in calls
        for requirement in cast(list[str], call["requirements"])
    }
    assert expected <= installed
    assert installed.isdisjoint(unexpected)
    torch_calls = [
        call
        for call in calls
        if "torch==2.9.0+cu129" in cast(list[str], call["requirements"])
    ]
    assert len(torch_calls) == 1
    assert torch_calls[0]["args"][:3] == [
        "install",
        "--index-url",
        "https://download.pytorch.org/whl/cu129",
    ]
    assert "torchcodec>=0.8,<0.9" not in cast(
        list[str], torch_calls[0]["requirements"]
    )
    assert "-c" in cast(list[str], torch_calls[0]["args"])
    assert expected <= set(cast(list[str], torch_calls[0]["constraints"]))
    runtime_calls = [
        call
        for call in calls
        if any(
            requirement in cast(list[str], call["requirements"])
            for requirement in ("transformers==5.0.0", "torchcodec>=0.8,<0.9")
        )
    ]
    if profile_id in {"moss_torch", "speech_quality"}:
        assert len(runtime_calls) == 1
        assert "--index-url" not in cast(list[str], runtime_calls[0]["args"])
        assert "-c" in cast(list[str], runtime_calls[0]["args"])
        assert "torchcodec>=0.8,<0.9" in cast(
            list[str], runtime_calls[0]["requirements"]
        )
        assert expected <= set(cast(list[str], runtime_calls[0]["constraints"]))
    downstream = [
        call
        for call in calls
        if any(argument == "-e" for argument in cast(list[str], call["args"]))
    ]
    assert downstream
    assert all(call["constraint"] for call in downstream)
    assert all(expected <= set(cast(list[str], call["constraints"])) for call in downstream)
    if profile_id in {"qwen_torch", "s2s_bicodec"}:
        profile_installer = (
            ENVIRONMENTS / "profiles" / profile_id / "install.sh"
        ).read_text()
        assert '--no-build-isolation "flash-attn==2.8.3"' in profile_installer
        if profile_id == "qwen_torch":
            assert all(
                any(
                    requirement.startswith("qwen-tts @ git+https://")
                    for requirement in call["constraints"]
                )
                for call in downstream
            )


def test_cosyvoice_verifier_checks_parent_gitlink_and_submodule_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    profile = next(
        profile for profile in _registry()["profiles"] if profile["id"] == "cosyvoice_vllm"
    )
    source = profile["source_trees"][0]
    root = tmp_path / "CosyVoice"
    (root / "cosyvoice" / "cli").mkdir(parents=True)
    (root / "cosyvoice" / "cli" / "cosyvoice.py").touch()
    matcha = root / "third_party" / "Matcha-TTS"
    (matcha / "matcha").mkdir(parents=True)
    monkeypatch.setenv("COSYVOICE_SOURCE_ROOT", str(root))
    parent_revision = source["revision"]
    matcha_revision = source["submodules"][0]["revision"]
    observed_gitlink = matcha_revision
    observed_head = matcha_revision

    def check_output(args: list[str], *, text: bool) -> str:
        assert text is True
        if args[3] == "ls-tree":
            return f"160000 commit {observed_gitlink}\tthird_party/Matcha-TTS\n"
        return parent_revision if Path(args[2]) == root else observed_head

    monkeypatch.setattr(verify.subprocess, "check_output", check_output)
    report = verify._verify_source_tree("cosyvoice_vllm", source)
    assert report["revision"] == parent_revision
    assert report["submodules"] == [
        {
            "path": "third_party/Matcha-TTS",
            "gitlink_revision": matcha_revision,
            "revision": matcha_revision,
        }
    ]

    observed_gitlink = "0" * 40
    with pytest.raises(RuntimeError, match="gitlink"):
        verify._verify_source_tree("cosyvoice_vllm", source)
    observed_gitlink = matcha_revision
    observed_head = "1" * 40
    with pytest.raises(RuntimeError, match="submodule.*revision"):
        verify._verify_source_tree("cosyvoice_vllm", source)


def test_qwen_translation_verifier_checks_pinned_accelerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    checked: list[str] = []

    monkeypatch.setattr(verify, "_check", lambda name, _specifier: f"checked-{name}")
    monkeypatch.setattr(
        verify,
        "_check_requirement",
        lambda requirement: checked.append(str(requirement)) or "1.12.0",
    )
    monkeypatch.setattr(verify.subprocess, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(version=SimpleNamespace(cuda="12.9")),
    )

    report = verify.verify("qwen_translation")

    assert checked == ["accelerate==1.12.0"]
    assert report["versions"]["accelerate"] == "1.12.0"


def test_conda_version_reads_the_single_matching_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    metadata_root = tmp_path / "conda-meta"
    metadata_root.mkdir()
    (metadata_root / "ffmpeg-6.1.1-h123.json").write_text(
        json.dumps({"name": "ffmpeg", "version": "6.1.1"}),
        encoding="utf-8",
    )

    assert verify._conda_version(tmp_path, "ffmpeg") == "6.1.1"


def test_conda_version_rejects_a_missing_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))

    with pytest.raises(RuntimeError, match="ffmpeg.*0 installed records"):
        verify._conda_version(tmp_path, "ffmpeg")


def test_conda_version_rejects_duplicate_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    metadata_root = tmp_path / "conda-meta"
    metadata_root.mkdir()
    for build in ("h123", "h456"):
        (metadata_root / f"ffmpeg-6.1.1-{build}.json").write_text(
            json.dumps({"name": "ffmpeg", "version": "6.1.1"}),
            encoding="utf-8",
        )

    with pytest.raises(RuntimeError, match="ffmpeg.*2 installed records"):
        verify._conda_version(tmp_path, "ffmpeg")


def test_common_installer_requires_explicit_absolute_python() -> None:
    result = subprocess.run(
        [str(ENVIRONMENTS / "_common" / "install.sh"), "qwen_torch", "python"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "absolute path" in result.stderr


def test_legacy_installer_fails_before_running_target_python() -> None:
    result = subprocess.run(
        [str(ENVIRONMENTS / "profiles" / "stable_codec" / "install.sh"), "/missing/python"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "legacy sidecar" in result.stderr


def test_activate_accepts_verified_workspace_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    activate = cast(Any, _activate_module(monkeypatch))
    profile_id = "qwen_translation"
    profile = activate.load_profiles()[profile_id]
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.touch()
    (tmp_path / activate.MANIFEST).write_text(
        json.dumps(
            {
                "schema": 1,
                "profile": profile_id,
                "status": profile["status"],
                "kind": profile["kind"],
                "python": str(python),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(activate.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(activate.sys, "executable", str(python))

    assert activate.validate(profile_id)["profile"] == profile_id


@pytest.mark.parametrize(
    ("field", "value"),
    (("profile", "translation_quality"), ("kind", "sidecar"), ("python", "")),
)
def test_activate_rejects_manifest_that_does_not_match_active_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    activate = cast(Any, _activate_module(monkeypatch))
    profile_id = "qwen_translation"
    profile = activate.load_profiles()[profile_id]
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.touch()
    manifest = {
        "schema": 1,
        "profile": profile_id,
        "status": profile["status"],
        "kind": profile["kind"],
        "python": str(python),
    }
    manifest[field] = value
    (tmp_path / activate.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(activate.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(activate.sys, "executable", str(python))

    with pytest.raises(RuntimeError, match="manifest"):
        activate.validate(profile_id)


@pytest.mark.parametrize("profile", sorted(REQUIRED_PROFILES))
def test_each_profile_has_documentation(profile: str) -> None:
    readme = ENVIRONMENTS / "profiles" / profile / "README.md"
    assert readme.is_file()
    assert profile in (ENVIRONMENTS / "environments.toml").read_text()
