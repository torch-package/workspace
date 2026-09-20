"""Keep script access to workspace-private source contracts centralized."""

from __future__ import annotations

import ast
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).parents[1]
_ALLOWED_PRIVATE_IMPORTS: dict[Path, set[tuple[str, str]]] = {
    # These workflows own the corresponding adapter contracts: they bind a
    # pinned tokenizer, publish UniST manifests, or migrate the MOSS schema.
    Path("scripts/anydataset_store/audio_tokenizer_view.py"): {
        ("zhuyin._audio_tokenizer_bindings", "audio_tokenizer_binding"),
    },
    Path("scripts/_audio_tokenizers.py"): {
        ("zhuyin._audio_tokenizer_bindings", "audio_tokenizer_binding"),
        ("zhuyin._audio_tokenizer_bindings", "audio_tokenizer_names"),
        ("zhuyin._model_factories", "audio_bpe"),
        ("zhuyin._model_factories", "bicodec_detokenizer"),
        ("zhuyin._model_factories", "audio_tokenizer_factory"),
    },
    # The GLM segment rebuild owns its pinned private contract: the GLM
    # tokenizer factory that matches the token store being repaired.
    Path("scripts/emilia/rebuild_glm4_en_segment.py"): {
        ("zhuyin._model_factories", "audio_tokenizer_factory"),
    },
    Path("scripts/wmt19/_workspace.py"): {
        ("zhuyin._model_factories", "qwen_translation_estimator"),
        ("zhuyin._model_factories", "qwen_translation_factory"),
        ("zhuyin.datasets.wmt19._cosyvoice", "DEFAULT_PROMPT_ID"),
    },
    Path("scripts/wmt19/qwen_tts/_resource.py"): {
        ("zhuyin.datasets.wmt19", "_qwen_tts_selection"),
        (
            "zhuyin.datasets.wmt19._qwen_translation_speech",
            "QwenSpeechProviderFactory",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_translation_speech",
            "qwen_speech_provider_id",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "SPEAKER_GRID_DEFAULT_VARIANT",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "SPEAKER_GRID_MANIFEST_NAME",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "SPEAKER_GRID_SUMMARY_MANIFEST_NAME",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "SPEAKER_GRID_V2_PROVIDER_ID",
        ),
        ("zhuyin.datasets.wmt19._qwen_tts_resource", "SpeakerGridResource"),
        ("zhuyin.datasets.wmt19._qwen_tts_resource", "SpeakerGridRow"),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "load_speaker_grid_manifest",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "published_speaker_grid_variant",
        ),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "speaker_grid_manifest_path",
        ),
        ("zhuyin.datasets.wmt19._qwen_tts_resource", "speaker_grid_resource"),
        ("zhuyin.datasets.wmt19._qwen_tts_resource", "speaker_grid_root"),
        (
            "zhuyin.datasets.wmt19._qwen_tts_resource",
            "speaker_grid_summary_manifest_path",
        ),
    },
    Path("scripts/anydataset_store/migrate_wmt19_longcat.py"): {
        ("zhuyin.datasets._longcat_migration", "convert_sample"),
    },
    Path("scripts/common_voice/bicodec_provider_profile.py"): {
        ("zhuyin._model_factories", "audio_tokenizer_factory"),
    },
    Path("scripts/unist/filter.py"): {
        ("zhuyin.datasets._unist_filter", "UNIST_RELEASE_ASSET"),
        ("zhuyin.datasets._unist_filter", "ensure_published"),
        ("zhuyin.datasets._unist_filter", "package_asset"),
        ("zhuyin.datasets._unist_filter", "publish"),
        ("zhuyin.datasets._unist_filter", "read_local_manifest"),
    },
    Path("scripts/wmt19/translation_filter.py"): {
        ("zhuyin.datasets.wmt19._filter_policy", "DEFAULT_DECISION_PERMISSIONS"),
    },
    Path("scripts/wmt19_tts/migrate_us_export.py"): {
        ("zhuyin.datasets.wmt19._moss", "MossProviderFactory"),
        ("zhuyin.datasets.wmt19._moss", "text_schema"),
        ("zhuyin.datasets.wmt19._moss", "waveform_schema"),
    },
}
_ALLOWED_PRIVATE_ATTRIBUTES: dict[Path, set[str]] = {
    Path("scripts/wmt19/_workspace.py"): {"_input_factory"},
    Path("scripts/anydataset_store/audio_tokenizer_view.py"): {"_binding"},
    Path("scripts/common_voice/bicodec_provider_profile.py"): {"_cpu"},
    Path("scripts/_audio_tokenizers.py"): {"_binding"},
    Path("scripts/anydataset_store/migrate_wmt19_longcat.py"): {
        "_binding",
        "_output_id",
    },
}


def test_scripts_cross_private_source_boundaries_only_in_owned_adapters() -> None:
    violations: list[str] = []
    for path in sorted((_REPOSITORY_ROOT / "scripts").rglob("*.py")):
        relative = path.relative_to(_REPOSITORY_ROOT)
        allowed = _ALLOWED_PRIVATE_IMPORTS.get(relative, set())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if not module.startswith("zhuyin"):
                    continue
                module_private = any(part.startswith("_") for part in module.split("."))
                for alias in node.names:
                    private = module_private or alias.name.startswith("_")
                    if private and (module, alias.name) not in allowed:
                        violations.append(f"{relative}:{node.lineno}: {module}:{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name
                    if (
                        module.startswith("zhuyin")
                        and any(part.startswith("_") for part in module.split("."))
                        and (module, "*") not in allowed
                    ):
                        violations.append(f"{relative}:{node.lineno}: {module}")
    assert violations == []


def test_scripts_only_access_private_attributes_on_owned_objects() -> None:
    violations: list[str] = []
    for path in sorted((_REPOSITORY_ROOT / "scripts").rglob("*.py")):
        relative = path.relative_to(_REPOSITORY_ROOT)
        allowed = _ALLOWED_PRIVATE_ATTRIBUTES.get(relative, set())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and not node.attr.startswith("__")
                and not (isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"})
                # os._exit is a documented process-lifetime API, not a private
                # resource interface. Keep its existing orphan-worker semantics.
                and not (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                    and node.attr == "_exit"
                )
                and node.attr not in allowed
            ):
                violations.append(f"{relative}:{node.lineno}: {node.attr}")
    assert violations == []
