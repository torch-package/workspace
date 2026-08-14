"""Benchmark one AnyTrain TTS backend on one visible GPU.

The entry separates cold model loading, the first completed request, and
steady batch throughput. Board telemetry is sampled through ``nvidia-smi`` so
vLLM worker and engine-core processes are included in memory/utilization data.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
import wave
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from anytrain.tts import (
    TTSAcousticEngine,
    TTSInferenceConfig,
    TTSOptions,
    TTSOutput,
    TTSTransformerEngine,
)
from anytrain.tts.cosyvoice import CosyVoiceTTS
from anytrain.tts.moss import MossTTS
from anytrain.tts.qwen import QwenCustomVoiceTTS

from scripts._argparse import positive_float, positive_int
from scripts._io import write_json
from zhuyin.env import dynamic_home
from zhuyin.models import (
    COSYVOICE2,
    COSYVOICE3,
    MOSS_AUDIO_TOKENIZER,
    MOSS_TTS,
    QWEN_TTS,
    Artifact,
)

DEFAULT_TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "A reliable speech system should remain clear under concurrent requests.",
    "今天我们测量语音合成的延迟、吞吐和显存占用。",
    "这是一条用于固定性能口径的短文本。",
    "Please read this sentence in a calm and natural voice.",
    "批量推理只有在输出顺序和音频质量都正确时才有意义。",
    "Inference engines should fail clearly when a backend is unsupported.",
    "最后一个样本用于避免所有请求都拥有完全相同的前缀。",
)


class TTSBackend(Protocol):
    def synthesize(
        self,
        text: str | Sequence[str],
        options: TTSOptions | None = None,
        **kwargs: object,
    ) -> TTSOutput | list[TTSOutput]: ...


@dataclass(frozen=True)
class BenchmarkConfig:
    backend: str
    model: str | None
    codec_model: str
    revision: str | None
    codec_revision: str | None
    cache_dir: Path | None
    local_files_only: bool
    transformer_engine: TTSTransformerEngine
    acoustic_engine: TTSAcousticEngine
    max_concurrency: int
    batch_size: int
    warmup_repeats: int
    repeats: int
    max_new_tokens: int | None
    speaker: str
    language: str
    instruction: str | None
    reference_audio: Path | None
    prompt_text: str | None
    device: str
    load_kwargs: Mapping[str, object]
    omni_kwargs: Mapping[str, object]
    telemetry_interval: float
    output_dir: Path
    texts: tuple[str, ...]


@dataclass(frozen=True)
class RunMetrics:
    seconds: float
    samples: int
    audio_seconds: float
    samples_per_second: float
    audio_realtime: float


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    if config.output_dir.exists():
        raise FileExistsError(f"benchmark output already exists: {config.output_dir}")
    config.output_dir.mkdir(parents=True)
    telemetry = BoardTelemetry(config.telemetry_interval)
    started_at = _timestamp()
    telemetry.start()
    try:
        load_started = time.perf_counter()
        backend = load_backend(config)
        load_seconds = time.perf_counter() - load_started

        first_outputs, first = timed_synthesis(backend, config, 1)
        _write_wav(config.output_dir / "sample.wav", first_outputs[0])
        for _ in range(config.warmup_repeats):
            timed_synthesis(backend, config, config.batch_size)
        steady = [
            timed_synthesis(backend, config, config.batch_size)[1]
            for _ in range(config.repeats)
        ]
    finally:
        telemetry.stop()

    samples = telemetry.samples
    report = {
        "schema": "workspace-tts-performance-v1",
        "started_at": started_at,
        "ended_at": _timestamp(),
        "config": config_payload(config),
        "runtime": runtime_payload(),
        "load_seconds": load_seconds,
        "first_completed_request": asdict(first),
        "steady_runs": [asdict(item) for item in steady],
        "steady_aggregate": asdict(aggregate(steady)),
        "telemetry": telemetry_summary(samples),
        "artifacts": {
            "sample_audio": str(config.output_dir / "sample.wav"),
            "telemetry": str(config.output_dir / "telemetry.json"),
        },
    }
    write_json(config.output_dir / "telemetry.json", samples)
    write_json(config.output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


def load_backend(config: BenchmarkConfig) -> TTSBackend:
    inference = TTSInferenceConfig(
        transformer_engine=config.transformer_engine,
        acoustic_engine=config.acoustic_engine,
        max_concurrency=config.max_concurrency,
    )
    load_kwargs = dict(config.load_kwargs)
    local_source = _local_model_source(config.model)
    artifact: Artifact | None = None
    omni_qwen = (
        config.backend == "qwen"
        and config.transformer_engine is TTSTransformerEngine.VLLM_OMNI
    )
    if omni_qwen:
        if local_source is not None:
            raise ValueError(
                "Qwen vLLM-Omni requires a Hugging Face repo ID; pass --model "
                "as repo/name and use --revision, not a local snapshot path."
            )
        source = config.model or QWEN_TTS.repo
    elif local_source is not None:
        source = local_source
    else:
        artifact = _model_artifact(config.backend, config.model, config.revision)
        source = artifact.ensure(
            cache_dir=config.cache_dir,
            local_files_only=config.local_files_only,
        )
    if config.backend == "cosyvoice":
        if artifact is not None and artifact.repo == COSYVOICE2.repo:
            load_kwargs.setdefault("version", "v2")
        loader = cast(Any, CosyVoiceTTS.from_pretrained)
        return cast(
            TTSBackend,
            loader(
                source,
                device=config.device,
                inference=inference,
                **load_kwargs,
            ),
        )
    common: dict[str, object] = {
        "inference": inference,
        "omni_kwargs": config.omni_kwargs,
        "local_files_only": True,
    }
    if config.backend == "qwen":
        loader = cast(Any, QwenCustomVoiceTTS.from_pretrained)
        return cast(
            TTSBackend,
            loader(
                source,
                speaker=config.speaker,
                language=config.language,
                **common,
                **load_kwargs,
            ),
        )
    if config.backend == "moss":
        codec = _codec_artifact(config.codec_model, config.codec_revision).ensure(
            cache_dir=config.cache_dir,
            local_files_only=config.local_files_only,
        )
        loader = cast(Any, MossTTS.from_pretrained)
        return cast(
            TTSBackend,
            loader(
                source,
                codec_model=codec,
                language=config.language,
                **common,
                **load_kwargs,
            ),
        )
    raise ValueError(f"unsupported TTS backend: {config.backend!r}")


def _local_model_source(model: str | None) -> Path | None:
    """Resolve an existing local model directory without materializing an artifact."""

    if model is None:
        return None
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    if candidate.is_absolute() or model.startswith((".", "~")):
        raise FileNotFoundError(f"local TTS model directory does not exist: {model}")
    return None


def _model_artifact(
    backend: str,
    model: str | None,
    revision: str | None,
) -> Artifact:
    defaults = {
        "cosyvoice": (COSYVOICE2, COSYVOICE3),
        "qwen": (QWEN_TTS,),
        "moss": (MOSS_TTS,),
    }
    try:
        candidates = defaults[backend]
    except KeyError as exc:
        raise ValueError(f"unsupported TTS backend: {backend!r}") from exc
    primary = candidates[-1]
    repo = primary.repo if model is None else model
    declared = next((item for item in candidates if item.repo == repo), None)
    if revision is None:
        if declared is None:
            raise ValueError("custom TTS models require a pinned revision.")
        return declared
    if declared is not None and revision == declared.revision:
        return declared
    return Artifact.custom(f"{backend}-tts", repo, revision)


def _codec_artifact(model: str, revision: str | None) -> Artifact:
    if model == MOSS_AUDIO_TOKENIZER.repo and revision is None:
        return MOSS_AUDIO_TOKENIZER
    if model == MOSS_AUDIO_TOKENIZER.repo and revision == MOSS_AUDIO_TOKENIZER.revision:
        return MOSS_AUDIO_TOKENIZER
    if revision is None:
        raise ValueError("custom MOSS codec models require a pinned revision.")
    return Artifact.custom("moss-audio-tokenizer", model, revision)


def timed_synthesis(
    backend: TTSBackend,
    config: BenchmarkConfig,
    count: int,
) -> tuple[list[TTSOutput], RunMetrics]:
    texts = [config.texts[index % len(config.texts)] for index in range(count)]
    options_kwargs: dict[str, object] = {}
    if config.backend == "qwen":
        options_kwargs["speaker"] = config.speaker
        options_kwargs["language"] = config.language
    elif config.backend == "moss":
        options_kwargs["language"] = config.language
    if config.instruction is not None:
        options_kwargs["instruction"] = config.instruction
    if config.max_new_tokens is not None:
        options_kwargs["max_new_tokens"] = config.max_new_tokens
    options = TTSOptions(**cast(Any, options_kwargs))
    reference_kwargs: dict[str, object] = {}
    if config.reference_audio is not None:
        if count == 1:
            reference_kwargs["reference_audio"] = config.reference_audio
        else:
            reference_kwargs["reference_audios"] = [config.reference_audio] * count
    if config.backend == "cosyvoice" and config.prompt_text is not None:
        options = options.merged(TTSOptions(prompt_text=config.prompt_text))
    request: str | Sequence[str] = texts[0] if count == 1 else texts
    started = time.perf_counter()
    raw = backend.synthesize(request, options, **reference_kwargs)
    seconds = time.perf_counter() - started
    outputs = [raw] if isinstance(raw, TTSOutput) else list(raw)
    if len(outputs) != count:
        raise RuntimeError(
            f"TTS backend returned {len(outputs)} outputs for {count} requests."
        )
    audio_seconds = sum(output.duration for output in outputs)
    return outputs, RunMetrics(
        seconds=seconds,
        samples=count,
        audio_seconds=audio_seconds,
        samples_per_second=count / seconds,
        audio_realtime=audio_seconds / seconds,
    )


def aggregate(runs: Sequence[RunMetrics]) -> RunMetrics:
    seconds = sum(run.seconds for run in runs)
    samples = sum(run.samples for run in runs)
    audio_seconds = sum(run.audio_seconds for run in runs)
    return RunMetrics(
        seconds=seconds,
        samples=samples,
        audio_seconds=audio_seconds,
        samples_per_second=samples / seconds,
        audio_realtime=audio_seconds / seconds,
    )


class BoardTelemetry:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.samples: list[dict[str, object]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="nvidia-smi", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.interval * 4))

    def _run(self) -> None:
        while True:
            sample = board_sample()
            if sample is not None:
                self.samples.append(sample)
            if self._stop.wait(self.interval):
                return


def board_sample() -> dict[str, object] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        process = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    selected = _visible_physical_indexes()
    devices: list[dict[str, object]] = []
    for line in process.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            continue
        index = int(fields[0])
        if selected is not None and index not in selected:
            continue
        devices.append(
            {
                "index": index,
                "uuid": fields[1],
                "name": fields[2],
                "memory_total_mib": _number(fields[3]),
                "memory_used_mib": _number(fields[4]),
                "utilization_gpu_percent": _number(fields[5]),
                "power_watts": _number(fields[6]),
            }
        )
    return {"timestamp": _timestamp(), "devices": devices}


def telemetry_summary(samples: Sequence[Mapping[str, object]]) -> dict[str, object]:
    devices: dict[int, dict[str, object]] = {}
    for sample in samples:
        values = sample.get("devices")
        if not isinstance(values, Sequence):
            continue
        for value in values:
            if not isinstance(value, Mapping):
                continue
            index = value.get("index")
            if not isinstance(index, int):
                continue
            entry = devices.setdefault(
                index,
                {
                    "index": index,
                    "name": value.get("name"),
                    "samples": 0,
                    "memory_used_mib": [],
                    "utilization_gpu_percent": [],
                    "power_watts": [],
                },
            )
            entry["samples"] = cast(int, entry["samples"]) + 1
            for key in ("memory_used_mib", "utilization_gpu_percent", "power_watts"):
                number = value.get(key)
                if isinstance(number, (int, float)):
                    cast(list[float], entry[key]).append(float(number))
    summaries: list[dict[str, object]] = []
    for index in sorted(devices):
        entry = devices[index]
        summary = {key: value for key, value in entry.items() if not isinstance(value, list)}
        for key in ("memory_used_mib", "utilization_gpu_percent", "power_watts"):
            values = cast(list[float], entry[key])
            summary[f"{key}_peak"] = max(values) if values else None
            summary[f"{key}_mean"] = sum(values) / len(values) if values else None
        summaries.append(summary)
    return {"sample_count": len(samples), "devices": summaries}


def runtime_payload() -> dict[str, object]:
    packages = {
        name: _package_version(name)
        for name in ("anytrain", "torch", "transformers", "vllm", "vllm-omni")
    }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "packages": packages,
    }


def config_payload(config: BenchmarkConfig) -> dict[str, object]:
    payload = asdict(config)
    payload["transformer_engine"] = config.transformer_engine.value
    payload["acoustic_engine"] = config.acoustic_engine.value
    payload["cache_dir"] = None if config.cache_dir is None else str(config.cache_dir)
    payload["reference_audio"] = (
        None if config.reference_audio is None else str(config.reference_audio)
    )
    payload["output_dir"] = str(config.output_dir)
    return payload


def _write_wav(path: Path, output: TTSOutput) -> None:
    waveform = output.waveform.detach().to(device="cpu", dtype=torch.float32)
    waveform = waveform.mean(dim=0).clamp(-1.0, 1.0)
    pcm = (waveform * 32767.0).round().to(dtype=torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(output.sample_rate)
        stream.writeframes(pcm)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cosyvoice", "qwen", "moss"), required=True)
    parser.add_argument(
        "--model",
        help="Hugging Face repo ID or an existing local model snapshot directory.",
    )
    parser.add_argument("--codec-model", default=MOSS_AUDIO_TOKENIZER.repo)
    parser.add_argument("--revision")
    parser.add_argument("--codec-revision")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--transformer-engine",
        choices=tuple(engine.value for engine in TTSTransformerEngine),
        default=TTSTransformerEngine.TORCH.value,
    )
    parser.add_argument(
        "--acoustic-engine",
        choices=tuple(engine.value for engine in TTSAcousticEngine),
        default=TTSAcousticEngine.TORCH.value,
    )
    parser.add_argument("--max-concurrency", type=positive_int, default=1)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--warmup-repeats", type=int, default=1)
    parser.add_argument("--repeats", type=positive_int, default=2)
    parser.add_argument("--max-new-tokens", type=positive_int)
    parser.add_argument("--speaker", default="Vivian")
    parser.add_argument("--language", default="English")
    parser.add_argument("--instruction")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--prompt-text")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--load-kwargs", default="{}")
    parser.add_argument("--omni-kwargs", default="{}")
    parser.add_argument("--telemetry-interval", type=positive_float, default=0.5)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--text", action="append", dest="texts")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    if args.warmup_repeats < 0:
        raise ValueError("warmup_repeats must be non-negative.")
    reference_audio = args.reference_audio
    if reference_audio is not None and not reference_audio.is_file():
        raise FileNotFoundError(f"reference audio does not exist: {reference_audio}")
    output_dir = args.output_dir
    if output_dir is None:
        run = f"{_timestamp_path()}-{uuid.uuid4().hex[:8]}"
        output_dir = dynamic_home() / "debug" / "anytrain" / "tts-performance" / args.backend / run
    return BenchmarkConfig(
        backend=args.backend,
        model=args.model,
        codec_model=args.codec_model,
        revision=args.revision,
        codec_revision=args.codec_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        transformer_engine=TTSTransformerEngine(args.transformer_engine),
        acoustic_engine=TTSAcousticEngine(args.acoustic_engine),
        max_concurrency=args.max_concurrency,
        batch_size=args.batch_size,
        warmup_repeats=args.warmup_repeats,
        repeats=args.repeats,
        max_new_tokens=args.max_new_tokens,
        speaker=args.speaker,
        language=args.language,
        instruction=args.instruction,
        reference_audio=reference_audio,
        prompt_text=args.prompt_text,
        device=args.device,
        load_kwargs=_json_mapping(args.load_kwargs, "load_kwargs"),
        omni_kwargs=_json_mapping(args.omni_kwargs, "omni_kwargs"),
        telemetry_interval=args.telemetry_interval,
        output_dir=output_dir,
        texts=tuple(args.texts or DEFAULT_TEXTS),
    )


def _json_mapping(value: str, name: str) -> Mapping[str, object]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict) or any(not isinstance(key, str) for key in parsed):
        raise TypeError(f"{name} must be a JSON object with string keys.")
    return cast(dict[str, object], parsed)


def _visible_physical_indexes() -> frozenset[int] | None:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None:
        return None
    indexes: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if token.isdigit():
            indexes.add(int(token))
    return frozenset(indexes) if indexes else None


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _timestamp_path() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


if __name__ == "__main__":
    main()
