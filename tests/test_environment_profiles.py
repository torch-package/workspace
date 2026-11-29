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
import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ROOT / "environments"
REQUIRED_PROFILES = {
    "bicodec",
    "dac",
    "dac_training",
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
    "s2s_qwen35",
    "stable_codec",
}


def _registry() -> dict[str, Any]:
    with (ENVIRONMENTS / "default.yaml").open("rb") as handle:
        return cast(dict[str, Any], yaml.safe_load(handle))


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
    assert payload["schema"] == 2
    runtimes = payload["runtimes"]
    runtime_ids = [runtime["id"] for runtime in runtimes]
    assert len(runtime_ids) == len(set(runtime_ids))
    profiles = payload["profiles"]
    ids = [profile["id"] for profile in profiles]
    assert len(ids) == len(set(ids))
    assert set(ids) == REQUIRED_PROFILES

    assert {profile["runtime"] for profile in profiles} <= set(runtime_ids)
    for runtime in runtimes:
        for field in (
            "name",
            "python",
            "cuda",
            "torch",
            "torchaudio",
            "torchcodec",
            "transformers",
            "torch_index",
            "installer",
            "verifier",
        ):
            assert isinstance(runtime[field], str)
        for field in (
            "anytrain_extras",
            "anytrain_contracts",
            "conda_requirements",
            "no_build_isolation_requirements",
            "requirements",
            "source_trees",
        ):
            assert isinstance(runtime[field], list)
        assert (ENVIRONMENTS / runtime["installer"]).is_file()
        assert (ENVIRONMENTS / runtime["verifier"]).is_file()

    for profile in profiles:
        assert profile["status"] in {"production", "probe", "legacy"}
        assert profile["scope"] in {"producer", "training", "sidecar"}
        assert isinstance(profile["runtime"], str)
        assert isinstance(profile["external_sources"], list)
        readme = ENVIRONMENTS / "profiles" / profile["id"] / "README.md"
        assert readme.is_file()
        documentation = readme.read_text()
        if profile["status"] == "legacy":
            assert "not a supported installer" in documentation
        else:
            assert f"environments/profiles/{profile['id']}/install.sh" in documentation
            assert "/absolute/path/to/python" in documentation


def test_registry_loader_validates_cross_profile_references() -> None:
    registry = cast(Any, _registry_module())
    profiles = registry.load_profiles()
    runtimes = registry.load_runtimes()
    assert set(profiles) == REQUIRED_PROFILES
    for profile_id, profile in profiles.items():
        for other in profile["incompatible"]:
            assert profile_id in profiles[other]["incompatible"]
    assert registry.profiles_for_runtime("torch_cuda129") == (
        "bicodec",
        "s2s_bicodec",
        "longcat",
        "qwen_translation",
        "qwen_torch",
        "speech_quality",
    )
    assert runtimes["torch_cuda129"]["profiles"] == list(
        registry.profiles_for_runtime("torch_cuda129")
    )
    assert registry.profiles_for_runtime("translation_quality_cuda129") == ("translation_quality",)
    assert registry.profiles_for_runtime("dac_cuda129") == (
        "dac",
        "dac_training",
    )
    assert registry.profiles_for_runtime("qwen35_cuda129") == ("s2s_qwen35",)
    assert runtimes["qwen35_cuda129"]["profiles"] == ["s2s_qwen35"]


def _runtime_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": "Test runtime",
        "kind": "workspace",
        "python": ">=3.12,<3.13",
        "cuda": "==12.9",
        "torch": "==2.9.1+cu129",
        "torchaudio": "==2.9.1+cu129",
        "torchcodec": "",
        "transformers": "==4.57.3",
        "torch_index": "https://download.pytorch.org/whl/cu129",
        "conda_requirements": [],
        "no_build_isolation_requirements": [],
        "anytrain_extras": [],
        "anytrain_contracts": [],
        "requirements": ["base-package==1.0"],
        "source_trees": [],
        "installer": "_common/verify.py",
        "verifier": "_common/verify.py",
    }
    entry.update(overrides)
    return entry


def _base_payload() -> dict[str, Any]:
    return {
        "schema": 2,
        "runtimes": [{"id": "shared", **_runtime_entry()}],
        "profiles": [
            {
                "id": "shared_profile",
                "name": "Shared profile",
                "status": "production",
                "scope": "producer",
                "runtime": "shared",
                "external_sources": [],
            }
        ],
    }


def test_location_loaders_default_to_fudan_and_accept_explicit_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = cast(Any, _registry_module())
    monkeypatch.delenv("LOCATION", raising=False)
    assert registry.DEFAULT_LOCATION == "fudan"
    assert registry.resolve_location() == "fudan"
    assert registry.resolve_location(location="hz") == "hz"
    monkeypatch.setenv("LOCATION", "hz")
    assert registry.resolve_location() == "hz"
    monkeypatch.delenv("LOCATION", raising=False)

    assert registry.load_runtimes() == registry.load_runtimes(location="fudan")
    assert registry.load_profiles() == registry.load_profiles(location="fudan")
    assert registry.load_profiles(location="hz") == registry.load_profiles(location="fudan")


def test_merge_registry_pins_one_field_and_replaces_lists() -> None:
    registry = cast(Any, _registry_module())
    base = _base_payload()

    merged = registry.merge_registry(base, {"runtimes": {"shared": {"torch": "==2.12.0"}}})
    runtimes, _ = registry._resolve_registry(merged)
    assert runtimes["shared"]["torch"] == "==2.12.0"
    assert runtimes["shared"]["torchaudio"] == "==2.9.1+cu129"
    assert runtimes["shared"]["name"] == "Test runtime"
    assert base["runtimes"][0]["torch"] == "==2.9.1+cu129"

    merged = registry.merge_registry(
        base, {"runtimes": {"shared": {"requirements": ["replacement==2.0"]}}}
    )
    runtimes, _ = registry._resolve_registry(merged)
    assert runtimes["shared"]["requirements"] == ["replacement==2.0"]


def test_merge_registry_adds_location_only_runtime_and_profile() -> None:
    registry = cast(Any, _registry_module())
    overlay = {
        "location": "hz",
        "runtimes": {"location_only": _runtime_entry(name="Location runtime")},
        "profiles": {
            "location_only_profile": {
                "name": "Location profile",
                "status": "production",
                "scope": "producer",
                "runtime": "location_only",
                "external_sources": [],
            }
        },
    }

    merged = registry.merge_registry(_base_payload(), overlay)
    runtimes, profiles = registry._resolve_registry(merged)
    profile = profiles["location_only_profile"]
    assert profile["runtime"] == "location_only"
    assert profile["runtime_name"] == "Location runtime"
    assert profile["runtime_installer"] == "_common/verify.py"
    assert profile["kind"] == "workspace"
    assert "location_only_profile" in profile["profiles"]
    assert runtimes["location_only"]["profiles"] == ["location_only_profile"]


def test_merge_registry_rejects_unknown_or_missing_overlay_fields() -> None:
    registry = cast(Any, _registry_module())
    base = _base_payload()

    merged = registry.merge_registry(base, {"runtimes": {"shared": {"bogus": "x"}}})
    with pytest.raises(ValueError, match="unknown fields: bogus"):
        registry._resolve_registry(merged)

    merged = registry.merge_registry(
        base, {"runtimes": {"location_only": {"torch": "==2.9.1+cu129"}}}
    )
    with pytest.raises(TypeError, match="field 'name' must be a string"):
        registry._resolve_registry(merged)

    incomplete = _runtime_entry()
    del incomplete["requirements"]
    merged = registry.merge_registry(base, {"runtimes": {"location_only": incomplete}})
    with pytest.raises(TypeError, match="field 'requirements' must be an array"):
        registry._resolve_registry(merged)


def test_workspace_huggingface_dependencies_do_not_enable_audio_extra() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        dependencies = tomllib.load(handle)["project"]["dependencies"]

    assert "anydataset>=3.0.0" in dependencies
    assert "datasets>=2" in dependencies
    assert "huggingface-hub>=0.20" in dependencies
    assert all("anydataset[" not in requirement for requirement in dependencies)
    assert all("datasets[audio]" not in requirement for requirement in dependencies)
    assert all(not requirement.startswith("torchcodec") for requirement in dependencies)


def test_registry_builds_complete_package_requirements() -> None:
    registry = cast(Any, _registry_module())
    profiles = registry.load_profiles()

    assert registry.package_requirements(profiles["qwen_torch"], registry.PYTORCH_FIELDS) == [
        "torch==2.9.1+cu129",
        "torchaudio==2.9.1+cu129",
    ]
    assert registry.package_requirements(profiles["moss_torch"], registry.PYTORCH_FIELDS) == [
        "torch==2.9.1+cu129",
        "torchaudio==2.9.1+cu129",
    ]
    assert registry.package_requirements(profiles["moss_torch"], registry.RUNTIME_FIELDS) == [
        "torchcodec>=0.8,<0.9",
        "transformers==5.0.0",
    ]
    assert registry.package_requirements(profiles["vllm_omni"], ("transformers",)) == [
        "transformers==5.15.0"
    ]
    assert registry.package_requirements(profiles["s2s_qwen35"], registry.RUNTIME_FIELDS) == [
        "torchcodec>=0.8,<0.9",
        "transformers==5.23.0",
    ]
    assert registry.package_requirements(profiles["vllm_omni"], registry.RUNTIME_FIELDS) == [
        "torchcodec>=0.15,<0.16",
        "transformers==5.15.0",
    ]
    assert (
        "qwen-tts @ https://codeload.github.com/QwenLM/Qwen3-TTS/tar.gz/"
        "022e286b98fbec7e1e916cb940cdf532cd9f488e#sha256="
        "c7129dc1399dac840ccd99ef62ebef82849378b9a5486f553b1264e59e1012e1"
    ) in registry.package_requirements(profiles["qwen_torch"])
    assert registry.package_requirements(profiles["cosyvoice_vllm"])[-2:] == [
        "vllm==0.11.0",
        "onnxruntime-gpu==1.20.2",
    ]


def test_registry_rejects_unpinned_direct_archives() -> None:
    registry = cast(Any, _registry_module())

    with pytest.raises(ValueError, match="codeload archive with SHA-256"):
        registry._validate_requirements(
            "test",
            ["package @ https://codeload.github.com/owner/repo/tar.gz/main"],
        )


def test_conflicting_tts_closures_are_explicit() -> None:
    profiles = cast(Any, _registry_module()).load_profiles()
    assert profiles["qwen_torch"]["transformers"] == "==4.57.3"
    assert "vllm_omni" in profiles["qwen_torch"]["incompatible"]
    assert profiles["vllm_omni"]["transformers"] == "==5.15.0"
    assert "qwen_torch" in profiles["vllm_omni"]["incompatible"]
    assert profiles["cosyvoice_vllm"]["external_sources"] == [
        "cosyvoice@074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "vllm==0.11.0",
        "onnxruntime-gpu==1.20.2",
    ]
    assert profiles["bicodec"]["torch"] == "==2.9.1+cu129"
    assert profiles["bicodec"]["transformers"] == "==4.57.3"
    assert profiles["bicodec"]["scope"] == "producer"
    assert profiles["dac"]["scope"] == "producer"
    assert profiles["dac"]["runtime"] == "dac_cuda129"
    assert "dac" in profiles["dac"]["anytrain_extras"]
    assert "flow" in profiles["dac"]["anytrain_extras"]
    assert profiles["dac"]["transformers"] == "==4.57.3"
    assert "hydra-core>=1.3,<1.4" in profiles["dac"]["requirements"]
    assert "descript-audio-codec==1.0.0" in profiles["dac"]["requirements"]
    assert "protobuf>=3.9.2,<3.20" in profiles["dac"]["requirements"]
    assert "qwen_torch" in profiles["dac"]["incompatible"]
    assert profiles["dac_training"]["scope"] == "training"
    assert profiles["dac_training"]["runtime"] == "dac_cuda129"
    assert "dac_training" not in profiles["dac"]["incompatible"]
    assert "s2s_bicodec" not in profiles["bicodec"]["incompatible"]
    assert profiles["s2s_bicodec"]["torch"] == "==2.9.1+cu129"
    assert profiles["s2s_bicodec"]["transformers"] == "==4.57.3"
    assert profiles["s2s_bicodec"]["scope"] == "training"
    assert "bicodec" not in profiles["s2s_bicodec"]["incompatible"]
    assert "hydra-core>=1.3,<1.4" in profiles["s2s_bicodec"]["requirements"]
    assert "flash-attn==2.8.3" in profiles["qwen_torch"]["requirements"]
    assert profiles["qwen_torch"]["runtime"] == "torch_cuda129"
    assert profiles["translation_quality"]["runtime"] == ("translation_quality_cuda129")
    assert "translation_quality" in profiles["qwen_torch"]["incompatible"]
    assert profiles["s2s_qwen35"]["transformers"] == "==5.23.0"
    assert profiles["s2s_qwen35"]["scope"] == "training"
    assert "s2s_bicodec" in profiles["s2s_qwen35"]["incompatible"]
    assert "qwen-tts" not in profiles["s2s_qwen35"]["anytrain_extras"]
    assert "s2s" in profiles["s2s_qwen35"]["anytrain_extras"]
    for requirement in (
        "causal-conv1d==1.7.0",
        "flash-attn==2.8.3",
        "flash-linear-attention==0.6.0",
        "liger-kernel==0.8.5",
    ):
        assert requirement in profiles["s2s_qwen35"]["requirements"]


def test_workflow_profiles_use_workspace_runtimes() -> None:
    profiles = cast(Any, _registry_module()).load_profiles()

    assert profiles["qwen_translation"]["kind"] == "workspace"
    assert "translation" in profiles["qwen_translation"]["anytrain_extras"]
    assert "accelerate==1.12.0" in profiles["qwen_translation"]["requirements"]
    assert profiles["translation_quality"]["kind"] == "workspace"
    assert {
        "bicleaner-ai==3.6",
        "tensorflow==2.20.0",
        "tf-keras==2.20.1",
    } <= set(profiles["translation_quality"]["requirements"])
    assert profiles["glm4"]["kind"] == "workspace"
    assert profiles["speech_quality"]["kind"] == "workspace"
    assert profiles["speech_quality"]["torchcodec"] == ">=0.8,<0.9"


def test_torchcodec_profiles_pin_ffmpeg() -> None:
    profiles = cast(Any, _registry_module()).load_profiles()

    for profile_id in ("dac", "moss_torch"):
        assert profiles[profile_id]["torchcodec"] == ">=0.8,<0.9"
        assert profiles[profile_id]["conda_requirements"] == ["ffmpeg==6.1.1"]
    for profile_id in ("longcat", "speech_quality", "s2s_qwen35"):
        assert profiles[profile_id]["torchcodec"] == ">=0.8,<0.9"
        assert profiles[profile_id]["conda_requirements"] == [
            "ffmpeg==6.1.1",
            "cuda-nvcc==12.9.86",
        ]
    for profile_id in ("vllm_omni", "moss_vllm_omni"):
        assert profiles[profile_id]["torchcodec"] == ">=0.15,<0.16"
        assert profiles[profile_id]["conda_requirements"] == ["ffmpeg==6.1.1"]


def test_nonproduction_profiles_expose_their_blocker() -> None:
    profiles = cast(Any, _registry_module()).load_profiles()
    assert profiles["moss_vllm_omni"]["status"] == "probe"
    assert profiles["moss_vllm_omni"]["anytrain_extras"] == ["tts-vllm-omni"]
    assert "1600/1606" in profiles["moss_vllm_omni"]["blocker"]
    assert profiles["cosyvoice_vllm"]["status"] == "legacy"
    assert "retired" in profiles["cosyvoice_vllm"]["blocker"]
    assert profiles["stable_codec"]["status"] == "legacy"
    assert profiles["stable_codec"]["python"] == ">=3.9,<3.10"
    assert profiles["stable_codec"]["kind"] == "sidecar"
    assert profiles["s2s_qwen35"]["status"] == "probe"
    assert "GPU verification" in profiles["s2s_qwen35"]["blocker"]


def test_qwen35_runtime_builds_cuda_extensions_for_every_verified_gpu() -> None:
    installer = (ENVIRONMENTS / "runtimes" / "qwen35_cuda129" / "install.sh").read_text()

    # The default arch list follows the build host's visible GPU; the shared
    # prefix has to carry kernels for every adapter it is verified on.
    assert 'TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9}"' in installer
    assert '--no-build-isolation "causal-conv1d==1.7.0"' in installer
    assert '--no-build-isolation "flash-attn==2.8.3"' in installer
    # Wheels come from the family directory through PIP_FIND_LINKS, never GitHub.
    assert "github.com" not in installer
    # setup.py otherwise tries a prebuilt wheel on GitHub and aborts when the
    # host is unreachable instead of compiling.
    assert "CAUSAL_CONV1D_FORCE_BUILD=TRUE" in installer
    # conda's CUDA headers and libraries only surface through env activation,
    # which never happens for the absolute-path interpreter the installer uses.
    assert 'export CPATH="${CUDA_HOME}/targets/${cuda_targets}/include' in installer
    assert 'export LIBRARY_PATH="${CUDA_HOME}/lib' in installer


def test_installers_delegate_to_common_layer_and_keep_dependency_skips_explicit() -> None:
    common = (ENVIRONMENTS / "_common" / "install.sh").read_text()
    assert "LOCATION" not in common
    assert "pip check" in common
    assert "WORKSPACE_INSTALL_PROJECTS_AS_WHEELS" in common
    assert "pip wheel --no-deps" in common
    for profile in REQUIRED_PROFILES:
        script = ENVIRONMENTS / "profiles" / profile / "install.sh"
        text = script.read_text()
        assert text.startswith("#!/usr/bin/env bash\nset -euo pipefail")
        assert "--no-deps" not in text
        assert "jobs/" not in text
        subprocess.run(["bash", "-n", str(script)], check=True)
    subprocess.run(["bash", "-n", str(ENVIRONMENTS / "_common" / "install.sh")], check=True)


def test_cosyvoice_installer_preserves_profile_runtime_and_source_import() -> None:
    script = (ENVIRONMENTS / "runtimes" / "cosyvoice_vllm_cuda128" / "install.sh").read_text()
    assert "requirements.txt" in script
    assert "filtered_requirements" in script
    assert "workspace_cosyvoice.pth" in script
    assert "WORKSPACE_PROFILE_TORCH" not in script
    assert "WORKSPACE_PROFILE_TRANSFORMERS" not in script
    profile = cast(Any, _registry_module()).load_profiles()["cosyvoice_vllm"]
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
    profile = registry.load_profiles()["stable_codec"]

    assert registry.package_requirements(profile, ("transformers",)) == []


@pytest.mark.parametrize(
    ("profile_id", "expected"),
    (
        (
            "qwen_torch",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==4.57.3",
                "flash-attn==2.8.3",
            },
        ),
        (
            "s2s_bicodec",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==4.57.3",
                "flash-attn==2.8.3",
                "hydra-core>=1.3,<1.4",
                "peft>=0.17.1,<0.21",
                "psutil>=5.9",
                "tensorboard>=2.14",
            },
        ),
        (
            "dac",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==4.57.3",
                "descript-audio-codec==1.0.0",
                "hydra-core>=1.3,<1.4",
                "protobuf>=3.9.2,<3.20",
                "tensorboard>=2.14,<2.21",
            },
        ),
        (
            "moss_torch",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==5.0.0",
            },
        ),
        (
            "qwen_translation",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==4.57.3",
                "accelerate==1.12.0",
            },
        ),
        (
            "translation_quality",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "transformers==4.57.3",
                "bicleaner-ai==3.6",
                "numpy>=1.26,<2",
                "tensorflow==2.20.0",
                "tf-keras==2.20.1",
            },
        ),
        (
            "speech_quality",
            {
                "torch==2.9.1+cu129",
                "torchaudio==2.9.1+cu129",
                "torchcodec>=0.8,<0.9",
                "transformers==4.57.3",
                "openai-whisper==20250625",
            },
        ),
    ),
)
def test_common_installer_passes_complete_registry_requirements_to_pip(
    tmp_path: Path,
    profile_id: str,
    expected: set[str],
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
        requirement for call in calls for requirement in cast(list[str], call["requirements"])
    }
    assert expected <= installed
    torch_calls = [
        call for call in calls if "torch==2.9.1+cu129" in cast(list[str], call["requirements"])
    ]
    assert len(torch_calls) == 1
    assert torch_calls[0]["args"][:3] == [
        "install",
        "--index-url",
        "https://download.pytorch.org/whl/cu129",
    ]
    assert "torchcodec>=0.8,<0.9" not in cast(list[str], torch_calls[0]["requirements"])
    assert "-c" in cast(list[str], torch_calls[0]["args"])
    assert expected <= set(cast(list[str], torch_calls[0]["constraints"]))
    runtime_calls = [
        call
        for call in calls
        if any(
            requirement in cast(list[str], call["requirements"])
            for requirement in (
                "transformers==4.57.3",
                "transformers==5.0.0",
                "torchcodec>=0.8,<0.9",
            )
        )
    ]
    assert len(runtime_calls) == 1
    assert "--index-url" not in cast(list[str], runtime_calls[0]["args"])
    assert "-c" in cast(list[str], runtime_calls[0]["args"])
    runtime_requirements = cast(list[str], runtime_calls[0]["requirements"])
    if profile_id == "translation_quality":
        assert runtime_requirements == ["transformers==4.57.3"]
    else:
        assert "torchcodec>=0.8,<0.9" in runtime_requirements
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
        runtime_installer = (ENVIRONMENTS / "runtimes" / "torch_cuda129" / "install.sh").read_text()
        assert "for attempt in 1 2 3" in runtime_installer
        assert "for package in longcat-audio-codec qwen-tts spark-tts" in (runtime_installer)
        assert '--no-build-isolation "psutil>=5.9"' in runtime_installer
        assert '--no-build-isolation "flash-attn==2.8.3"' in runtime_installer
        if profile_id == "qwen_torch":
            assert all(
                any(
                    requirement.startswith("qwen-tts @ https://codeload.github.com/")
                    for requirement in call["constraints"]
                )
                for call in downstream
            )


def test_cosyvoice_verifier_checks_parent_gitlink_and_submodule_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    profile = cast(Any, _registry_module()).load_profiles()["cosyvoice_vllm"]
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


def test_verifier_checks_archive_revision_and_sha256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    revision = "1" * 40
    sha256 = "2" * 64
    requirement = Requirement(
        f"package @ https://codeload.github.com/owner/repo/tar.gz/{revision}#sha256={sha256}"
    )
    payload = {
        "archive_info": {"hashes": {"sha256": sha256}},
        "url": f"https://github.com/owner/repo/archive/{revision}.tar.gz",
    }
    distribution = SimpleNamespace(read_text=lambda _name: json.dumps(payload))
    monkeypatch.setattr(verify, "_check", lambda _name, _specifier: "1.0.0")
    monkeypatch.setattr(
        verify.importlib.metadata,
        "distribution",
        lambda _name: distribution,
    )

    assert verify._check_requirement(requirement) == "1.0.0"
    payload["archive_info"] = {"hashes": {"sha256": "3" * 64}}
    with pytest.raises(RuntimeError, match="archive SHA-256"):
        verify._check_requirement(requirement)


def test_qwen_translation_verifier_checks_pinned_accelerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify = cast(Any, _verify_module(monkeypatch))
    checked: list[str] = []
    contracts: list[str] = []

    monkeypatch.setattr(verify, "_check", lambda name, _specifier: f"checked-{name}")
    monkeypatch.setattr(
        verify,
        "_check_requirement",
        lambda requirement: checked.append(str(requirement)) or "1.12.0",
    )
    monkeypatch.setattr(verify.subprocess, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        verify,
        "_conda_version",
        lambda _prefix, name: "12.9.86" if name == "cuda-nvcc" else "6.1.1",
    )
    monkeypatch.setattr(verify.importlib, "import_module", lambda _name: SimpleNamespace())
    environments = ModuleType("anytrain.tts.environments")
    environments.environment_contract = lambda contract_id: SimpleNamespace(  # type: ignore[attr-defined]
        validate=lambda: contracts.append(contract_id)
    )
    monkeypatch.setitem(sys.modules, "anytrain.tts.environments", environments)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(version=SimpleNamespace(cuda="12.9")),
    )

    report = verify.verify("qwen_translation")

    assert "accelerate==1.12.0" in checked
    assert report["versions"]["accelerate"] == "1.12.0"
    assert contracts == ["qwen_torch"]
    assert report["schema"] == 2
    assert report["runtime"] == "torch_cuda129"
    assert "qwen_torch" in report["profiles"]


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


def test_activate_accepts_shared_runtime_for_each_listed_profile(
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
                "schema": 2,
                "runtime": profile["runtime"],
                "profiles": profile["profiles"],
                "kind": profile["kind"],
                "python": str(python),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(activate.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(activate.sys, "executable", str(python))

    assert activate.validate(profile_id)["runtime"] == "torch_cuda129"
    assert activate.validate("speech_quality")["runtime"] == "torch_cuda129"


def test_activate_accepts_schema_one_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    (tmp_path / activate.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(activate.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(activate.sys, "executable", str(python))

    assert activate.validate(profile_id)["profile"] == profile_id


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("runtime", "moss_torch_cuda129"),
        ("profiles", ["bicodec"]),
        ("kind", "sidecar"),
        ("python", ""),
    ),
)
def test_activate_rejects_manifest_that_does_not_match_active_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    activate = cast(Any, _activate_module(monkeypatch))
    profile_id = "qwen_translation"
    profile = activate.load_profiles()[profile_id]
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.touch()
    manifest = {
        "schema": 2,
        "runtime": profile["runtime"],
        "profiles": profile["profiles"],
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
    assert profile in (ENVIRONMENTS / "default.yaml").read_text()
