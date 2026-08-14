from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anytrain.tts import TTSOptions, TTSOutput

from scripts.tts.benchmark import (
    BenchmarkConfig,
    TTSAcousticEngine,
    TTSTransformerEngine,
    _codec_artifact,
    _local_model_source,
    _model_artifact,
    aggregate,
    config_payload,
    telemetry_summary,
    timed_synthesis,
)
from zhuyin.models import (
    COSYVOICE2,
    COSYVOICE3,
    MOSS_AUDIO_TOKENIZER,
    MOSS_TTS,
    QWEN_TTS,
)


class FakeBackend:
    options: TTSOptions | None = None

    def synthesize(self, text, options=None, **kwargs):
        self.options = options
        del kwargs
        count = 1 if isinstance(text, str) else len(text)
        outputs = [
            TTSOutput(
                waveform=torch.ones(1, 240),
                sample_rate=24000,
                duration=0.01,
            )
            for _ in range(count)
        ]
        return outputs[0] if count == 1 else outputs


def _config(tmp_path: Path) -> BenchmarkConfig:
    return BenchmarkConfig(
        backend="qwen",
        model=None,
        codec_model="codec",
        revision=None,
        codec_revision=None,
        cache_dir=None,
        local_files_only=True,
        transformer_engine=TTSTransformerEngine.VLLM_OMNI,
        acoustic_engine=TTSAcousticEngine.TORCH,
        max_concurrency=2,
        batch_size=2,
        warmup_repeats=0,
        repeats=1,
        max_new_tokens=16,
        speaker="Vivian",
        language="English",
        instruction=None,
        reference_audio=None,
        prompt_text=None,
        device="auto",
        load_kwargs={},
        omni_kwargs={},
        telemetry_interval=0.5,
        output_dir=tmp_path,
        texts=("first", "second"),
    )


def test_timed_synthesis_and_aggregate_report_batch_rates(tmp_path: Path) -> None:
    backend = FakeBackend()
    outputs, run = timed_synthesis(backend, _config(tmp_path), 2)

    assert len(outputs) == 2
    assert run.samples == 2
    assert run.audio_seconds == 0.02
    assert aggregate([run, run]).samples == 4
    assert backend.options is not None
    assert backend.options.language == "English"


def test_cosyvoice_request_does_not_receive_unsupported_language(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = BenchmarkConfig(**{**config.__dict__, "backend": "cosyvoice"})
    backend = FakeBackend()

    timed_synthesis(backend, config, 1)

    assert backend.options is not None
    assert backend.options.language is None


def test_config_payload_serializes_engine_and_paths(tmp_path: Path) -> None:
    payload = config_payload(_config(tmp_path))

    assert payload["transformer_engine"] == "vllm_omni"
    assert payload["acoustic_engine"] == "torch"
    assert payload["output_dir"] == str(tmp_path)


def test_telemetry_summary_aggregates_each_board() -> None:
    samples = [
        {
            "devices": [
                {
                    "index": 6,
                    "name": "GPU",
                    "memory_used_mib": 100.0,
                    "utilization_gpu_percent": 20.0,
                    "power_watts": 50.0,
                }
            ]
        },
        {
            "devices": [
                {
                    "index": 6,
                    "name": "GPU",
                    "memory_used_mib": 200.0,
                    "utilization_gpu_percent": 40.0,
                    "power_watts": 70.0,
                }
            ]
        },
    ]

    summary = telemetry_summary(samples)

    assert summary["sample_count"] == 2
    device = cast(list[dict[str, Any]], summary["devices"])[0]
    assert device["memory_used_mib_peak"] == 200.0
    assert device["utilization_gpu_percent_mean"] == 30.0


def test_benchmark_model_artifacts_resolve_defaults_and_pinned_customs() -> None:
    assert _model_artifact("qwen", None, None) is QWEN_TTS
    assert _model_artifact("moss", None, None) is MOSS_TTS
    assert _model_artifact("cosyvoice", None, None) is COSYVOICE3
    assert _model_artifact("cosyvoice", COSYVOICE2.repo, None) is COSYVOICE2
    assert _codec_artifact(MOSS_AUDIO_TOKENIZER.repo, None) is MOSS_AUDIO_TOKENIZER

    revision = "f" * 40
    custom = _model_artifact("qwen", "owner/custom-qwen", revision)
    codec = _codec_artifact("owner/custom-codec", revision)
    cosyvoice2 = _model_artifact("cosyvoice", COSYVOICE2.repo, revision)
    assert (custom.repo, custom.revision) == ("owner/custom-qwen", revision)
    assert (codec.repo, codec.revision) == ("owner/custom-codec", revision)
    assert (cosyvoice2.repo, cosyvoice2.revision) == (COSYVOICE2.repo, revision)


def test_benchmark_custom_models_require_revisions() -> None:
    with pytest.raises(ValueError, match="custom TTS models require"):
        _model_artifact("qwen", "owner/custom-qwen", None)
    with pytest.raises(ValueError, match="custom MOSS codec models require"):
        _codec_artifact("owner/custom-codec", None)


def test_benchmark_accepts_existing_local_model_snapshot(tmp_path: Path) -> None:
    model = tmp_path / "snapshot"
    model.mkdir()

    assert _local_model_source(str(model)) == model.resolve()
    with pytest.raises(FileNotFoundError, match="local TTS model directory"):
        _local_model_source(str(tmp_path / "missing"))
