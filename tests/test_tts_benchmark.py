from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from anytrain.tts import TTSOptions, TTSOutput

from scripts._telemetry import GpuTelemetry
from scripts.tts import benchmark as script
from scripts.tts.benchmark import (
    BenchmarkConfig,
    TTSAcousticEngine,
    TTSTransformerEngine,
    _codec_artifact,
    _local_model_source,
    _model_artifact,
    aggregate,
    config_payload,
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


def test_benchmark_reuses_shared_gpu_telemetry() -> None:
    assert script.GpuTelemetry is GpuTelemetry


def test_benchmark_main_publishes_v2_report_and_shared_telemetry_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "run"
    config = BenchmarkConfig(
        **{
            **_config(output_dir).__dict__,
            "output_dir": output_dir,
            "telemetry_interval": 0.25,
        }
    )

    class FakeTelemetry:
        def __init__(
            self,
            *,
            reports_dir: Path,
            name: str,
            sample_interval: float,
        ) -> None:
            self.reports_dir = reports_dir
            self.name = name
            self.sample_interval = sample_interval
            self.started = False
            self.stopped = False
            telemetry_instances.append(self)

        def start(self) -> None:
            self.started = True
            self.reports_dir.joinpath("gpu_benchmark.csv").write_text(
                "sample_time_unix,index\n1.0,0\n",
                encoding="utf-8",
            )

        def stop(self) -> None:
            self.stopped = True

        def summary(self) -> dict[str, object]:
            assert self.started and self.stopped
            return {
                "available": True,
                "csv_path": str(self.reports_dir / "gpu_benchmark.csv"),
                "samples": 1,
            }

    telemetry_instances: list[FakeTelemetry] = []
    monkeypatch.setattr(script, "GpuTelemetry", FakeTelemetry)
    monkeypatch.setattr(script, "load_backend", lambda _config: FakeBackend())
    monkeypatch.setattr(script, "parse_args", lambda _argv: object())
    monkeypatch.setattr(script, "config_from_args", lambda _args: config)

    script.main([])

    telemetry = telemetry_instances[0]
    assert telemetry.reports_dir == output_dir
    assert telemetry.name == "benchmark"
    assert telemetry.sample_interval == 0.25
    assert telemetry.started and telemetry.stopped
    report = json.loads(output_dir.joinpath("report.json").read_text(encoding="utf-8"))
    telemetry_payload = json.loads(
        output_dir.joinpath("telemetry.json").read_text(encoding="utf-8")
    )
    assert report["schema"] == "workspace-tts-performance-v2"
    assert report["telemetry"] == telemetry_payload == {
        "available": True,
        "csv_path": str(output_dir / "gpu_benchmark.csv"),
        "samples": 1,
    }
    assert report["artifacts"] == {
        "sample_audio": str(output_dir / "sample.wav"),
        "telemetry": str(output_dir / "telemetry.json"),
        "telemetry_csv": str(output_dir / "gpu_benchmark.csv"),
    }
    assert output_dir.joinpath("sample.wav").is_file()
    assert output_dir.joinpath("gpu_benchmark.csv").is_file()


def test_benchmark_backend_error_is_not_replaced_by_telemetry_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "failed-run"
    config = BenchmarkConfig(
        **{
            **_config(output_dir).__dict__,
            "output_dir": output_dir,
        }
    )

    class FailingTelemetry:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            raise OSError("telemetry stop failed")

    monkeypatch.setattr(script, "GpuTelemetry", FailingTelemetry)
    monkeypatch.setattr(
        script,
        "load_backend",
        lambda _config: (_ for _ in ()).throw(RuntimeError("backend failed")),
    )
    monkeypatch.setattr(script, "parse_args", lambda _argv: object())
    monkeypatch.setattr(script, "config_from_args", lambda _args: config)

    with pytest.raises(RuntimeError, match="backend failed"):
        script.main([])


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
