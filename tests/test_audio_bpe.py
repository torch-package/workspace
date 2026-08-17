from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from anytrain.audio.bpe import CodecBPE, CodecBPETrainerSpec

from zhuyin.tokenizers.audio_bpe import (
    AUDIO_BPE_HOME_ENV,
    LEGACY_BPE_HOME_ENV,
    MANIFEST_FILE,
    STATE_FILE,
    Artifact,
)


def test_default_and_bicodec_artifacts_preserve_published_paths(tmp_path: Path) -> None:
    assert Artifact().path(root=tmp_path) == (
        tmp_path / "longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
    assert Artifact(tokenizer="bicodec").path(root=tmp_path) == (
        tmp_path / "bicodec/semantic/vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
    assert Artifact(tokenizer="bicodec", sample_limit=7).path(root=tmp_path).name == (
        "vocab_100k_minfreq_0_maxlen_none_codes_8192_samples_7"
    )


def test_artifact_root_precedence_and_legacy_environment_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = tmp_path / "explicit"
    configured = tmp_path / "configured"
    monkeypatch.setenv(AUDIO_BPE_HOME_ENV, str(configured))
    monkeypatch.setenv(LEGACY_BPE_HOME_ENV, str(tmp_path / "legacy"))

    assert Artifact().path(root=explicit).is_relative_to(explicit)
    assert Artifact().path().is_relative_to(configured)

    monkeypatch.delenv(AUDIO_BPE_HOME_ENV)
    with pytest.raises(RuntimeError, match="migrate to AUDIO_BPE_HOME"):
        Artifact().path()

    monkeypatch.delenv(LEGACY_BPE_HOME_ENV)
    monkeypatch.setenv(AUDIO_BPE_HOME_ENV, "")
    with pytest.raises(ValueError, match="must not be empty"):
        Artifact().path()


def test_artifact_manifest_validates_source_trainer_and_loaded_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = Artifact(tokenizer="bicodec", requested_vocab_size=100)
    trainer = CodecBPETrainerSpec(vocab_size=100, max_frames=123)
    artifact_dir = artifact.path(root=tmp_path)
    artifact_dir.mkdir(parents=True)
    (artifact_dir / STATE_FILE).write_text("{}", encoding="utf-8")
    source = {
        "kind": "qwen-speaker-grid",
        "input_id": "qwen-grid-v1",
        "manifest_digest": "sha256:test",
        "cell_count": 4,
    }
    artifact.write_manifest(
        artifact_dir,
        actual_vocab_size=101,
        source=source,
        trainer=trainer,
    )
    fake = SimpleNamespace(codebook_sizes=(8192,), vocab_size=101)
    monkeypatch.setattr(
        CodecBPE,
        "from_pretrained",
        classmethod(lambda _cls, _path: fake),
    )

    assert artifact.load(root=tmp_path, source=source, trainer=trainer) is fake

    (artifact_dir / STATE_FILE).write_text('{"tokens": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="state size|state sha256"):
        artifact.load(root=tmp_path, source=source, trainer=trainer)

    (artifact_dir / STATE_FILE).write_text("{}", encoding="utf-8")

    manifest_path = artifact_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source"]["cell_count"] = 5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source identity"):
        artifact.load(root=tmp_path, source=source, trainer=trainer)


def test_artifact_refuses_legacy_metadata_without_guessing(tmp_path: Path) -> None:
    artifact = Artifact()
    artifact_dir = artifact.path(root=tmp_path)
    artifact_dir.mkdir(parents=True)
    (artifact_dir / STATE_FILE).write_text("{}", encoding="utf-8")
    (artifact_dir / MANIFEST_FILE).write_text(
        json.dumps({"codec_name": "longcat", "vocab_size": 100_000}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fields do not match"):
        artifact.validate_manifest(artifact_dir)


def test_artifact_manifest_rejects_boolean_schema_version(tmp_path: Path) -> None:
    artifact = Artifact(requested_vocab_size=100)
    trainer = CodecBPETrainerSpec(vocab_size=100)
    artifact_dir = artifact.path(root=tmp_path)
    artifact_dir.mkdir(parents=True)
    (artifact_dir / STATE_FILE).write_text("{}", encoding="utf-8")
    artifact.write_manifest(
        artifact_dir,
        actual_vocab_size=101,
        source={"kind": "test"},
        trainer=trainer,
    )
    manifest_path = artifact_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(TypeError, match="schema_version must be an integer"):
        artifact.validate_manifest(artifact_dir)


def test_construct_and_path_do_not_import_anytrain(tmp_path: Path) -> None:
    code = """
import json
import sys
from pathlib import Path
from zhuyin.tokenizers.audio_bpe import Artifact
path = Artifact().path(root=Path(sys.argv[1]))
print(json.dumps({
    "path": str(path),
    "loaded": any(name == "anytrain" or name.startswith("anytrain.") for name in sys.modules),
}))
"""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
    }

    value = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", code, str(tmp_path)],
            env=environment,
            text=True,
        )
    )

    assert value["path"].startswith(str(tmp_path))
    assert value["loaded"] is False
