from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from anydataset.store import MaterializationStatus
from anydataset.types import AudioMeta, AudioView, Modality, Role, TextMeta, TextView

from scripts.wmt19.qwen_tts import tokenizer as script
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19 import _qwen_tts_resource as resource


def test_binding_preserves_legacy_identity_and_complete_output_schema(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, tokenizer="bicodec")
    source = _source()

    binding = script._binding(config, source=source)

    assert binding.input_id == "qwen-grid-universe"
    assert binding.dataset_id == "bicodec"
    assert binding.provider_id == audio_tokenizer_binding("bicodec").provider_id
    assert binding.output is AudioView.BICODEC
    audio = binding.schema[Role.DEFAULT, Modality.AUDIO]
    assert audio.views == frozenset({AudioView.BICODEC})
    assert audio.meta == frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID})
    assert binding.keep_schema is not None
    text = binding.keep_schema[Role.DEFAULT, Modality.TEXT]
    assert text.views == frozenset({TextView.TEXT, TextView.SPEAKERS})
    assert text.meta == frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG})


def test_status_is_read_only_and_reports_shared_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path, command="status")
    expected = MaterializationStatus(config.output_root, 12, 4, False)

    class FakeBinding:
        @staticmethod
        def status() -> MaterializationStatus:
            return expected

    monkeypatch.setattr(script, "_manifest_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(script, "_binding", lambda *_args, **_kwargs: FakeBinding())
    monkeypatch.setattr(
        script,
        "resolve_devices",
        lambda *_args, **_kwargs: pytest.fail("status must not resolve devices"),
    )

    summary = script.status(config)

    assert summary["completed_samples"] == 4
    assert summary["pending_samples"] == 8
    assert summary["source_manifest_digest"] == "sha256:source"


def test_produce_uses_one_binding_write_and_removes_recovery_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    statuses = iter(
        (
            MaterializationStatus(config.output_root, 8, 0, False),
            MaterializationStatus(config.output_root, 8, 8, True),
        )
    )
    writes: list[dict[str, object]] = []
    binding_calls: list[dict[str, object]] = []
    validations: list[str] = []
    runtime_factory = object()
    device_calls: list[object] = []

    class FakeBinding:
        input_id = "qwen-tts-grid-waveform-train"
        provider_id = "audio-tokenizer-v1:test"
        output = AudioView.BICODEC
        dataset_id = "bicodec"
        dataset_factory = object()
        provider_factory = object()

        @staticmethod
        def status(_options: object | None = None) -> MaterializationStatus:
            return next(statuses)

        @staticmethod
        def produce(_options: object, **kwargs: object) -> None:
            writes.append(kwargs)

    monkeypatch.setattr(script, "_manifest_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(
        script,
        "_binding",
        lambda *_args, **kwargs: (
            binding_calls.append(kwargs) or FakeBinding()
        ),
    )
    monkeypatch.setattr(
        script,
        "resolve_devices",
        lambda devices: device_calls.append(devices) or ("cuda:0", "cuda:1"),
    )
    monkeypatch.setattr(script, "audio_tokenizer_factory", lambda _name: runtime_factory)
    monkeypatch.setattr(
        script,
        "_validate_published_manifest",
        lambda *_args, **_kwargs: validations.append("manifest"),
    )
    monkeypatch.setattr(
        script,
        "_validate_tokenizer_grid",
        lambda *_args, **_kwargs: validations.append("grid"),
    )

    summary = script.produce(config)

    assert len(writes) == 1
    assert device_calls == ["auto"]
    assert writes[0]["device"] == ("cuda:0", "cuda:1")
    assert binding_calls[-1]["provider_factory"] is runtime_factory
    assert validations == ["manifest", "grid"]
    assert summary["sealed"] is True
    assert not script._recovery_marker(config.output_root).exists()


def test_ready_store_missing_manifest_cannot_be_attached_without_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)

    class FakeBinding:
        input_id = "qwen-tts-grid-waveform-train"
        provider_id = "audio-tokenizer-v1:test"
        output = AudioView.BICODEC
        dataset_id = "bicodec"

        @staticmethod
        def status() -> MaterializationStatus:
            return MaterializationStatus(config.output_root, 8, 8, True)

    monkeypatch.setattr(script, "_manifest_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(script, "_binding", lambda *_args, **_kwargs: FakeBinding())

    with pytest.raises(ValueError, match="missing its source manifest"):
        script.produce(config)

    assert not script._recovery_marker(config.output_root).exists()


@pytest.mark.parametrize("schema_version", (True, 1.0, "1"))
def test_recovery_marker_rejects_non_integer_schema_version(
    tmp_path: Path,
    schema_version: object,
) -> None:
    path = tmp_path / "recovery.json"
    expected = _source()
    observed = {**expected, "schema_version": schema_version}
    path.write_text(json.dumps(observed), encoding="utf-8")

    with pytest.raises(TypeError, match="schema_version must be an integer"):
        script._write_or_validate_recovery(path, expected)


def test_store_factory_returns_lifecycle_aware_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells = SimpleNamespace(universe_id=lambda: "qwen-grid-universe")
    grid = SimpleNamespace(cells=cells, close=lambda: pytest.fail("must stay open"))
    monkeypatch.setattr(script, "_manifest_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(
        script,
        "qwen_speaker_grid",
        lambda **_kwargs: SimpleNamespace(load=lambda: grid),
    )
    factory = script.StoreDatasetFactory(
        tmp_path,
        "train",
        "sha256:source",
        "qwen-grid-universe",
    )

    assert factory() is cells


def test_tokenizer_config_uses_backend_specific_batch_defaults(tmp_path: Path) -> None:
    longcat = script.tokenizer_config(
        input_root=tmp_path / "input",
        output_root=tmp_path / "longcat",
        tokenizer="longcat",
    )
    bicodec = script.tokenizer_config(
        input_root=tmp_path / "input",
        output_root=tmp_path / "bicodec",
        tokenizer="bicodec",
        num_workers=0,
        read_prefetch=8,
        write_workers=0,
        write_prefetch=16,
    )
    dac = script.tokenizer_config(
        input_root=tmp_path / "input",
        output_root=tmp_path / "dac",
        tokenizer="dac",
    )

    assert longcat.batch_size == 1
    assert dac.batch_size == 1
    assert bicodec.batch_size == 8
    assert bicodec.read_prefetch is None
    assert bicodec.write_prefetch is None


def test_parser_uses_typed_commands_and_resource_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource, "datasets_home", lambda: tmp_path / "datasets")

    args = script.parse_args(
        [
            "produce",
            "--tokenizer",
            "longcat",
            "--variant",
            "train_2_3",
        ]
    )
    config = script.config_from_args(args)

    assert config.command == "produce"
    assert config.input_root == (
        tmp_path / "datasets/wmt19/qwen_tts/speaker_grid/waveform/train_2_3"
    )
    assert config.output_root == (
        tmp_path
        / "datasets/wmt19/qwen_tts/speaker_grid/tokenizer/longcat/train_2_3"
    )
    assert config.batch_size == 1
    with pytest.raises(SystemExit):
        script.parse_args(["--tokenizer", "longcat"])


def test_parser_defaults_to_the_published_speaker_grid_variant() -> None:
    args = script.parse_args(["status", "--tokenizer", "longcat"])

    assert args.variant == resource.published_speaker_grid_variant()


def test_nested_roots_fail_before_materialization(tmp_path: Path) -> None:
    input_root = tmp_path / "grid"
    output_root = input_root / "bicodec"

    with pytest.raises(ValueError, match="must not be nested"):
        script._validate_roots(input_root, output_root)


def _config(
    tmp_path: Path,
    *,
    tokenizer: str = "bicodec",
    command: script.Command = "produce",
) -> script.TokenizerConfig:
    return script.tokenizer_config(
        command=command,
        input_root=tmp_path / "waveform",
        output_root=tmp_path / tokenizer,
        tokenizer=tokenizer,
    )


def _source() -> dict[str, object]:
    return {
        "schema_version": 1,
        "split": "train",
        "manifest_digest": "sha256:source",
        "universe_id": "qwen-grid-universe",
        "sample_count": 8,
        "speaker_count": 2,
        "row_count": 4,
    }
