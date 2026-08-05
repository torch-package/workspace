"""FLAC payload encoding and live storage projections for WMT19 MOSS-TTS.

Workers keep writing their existing per-sample JSONL metrics.  A lightweight
parent-process monitor tails those files, combines all devices, and projects
the final audio footprint for raw waveforms, PCM WAV, the actual stored FLAC,
and sparsely probed Ogg/Opus. Opus remains observational; FLAC is the physical
store contract and therefore fails fast when its encoder is unavailable.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from anydataset.types import AudioItem, AudioView, FileBytes

_TAR_BLOCK_BYTES = 512
_TAR_MEMBER_HEADER_BYTES = 512
_WAV_PCM16_HEADER_BYTES = 44
_MILESTONES = (1, 8, 32, 128, 512)


def encode_audio_file(
    item: AudioItem,
    *,
    audio_format: str,
    pcm_bits: int,
) -> AudioItem:
    """Encode one waveform item into the configured file payload."""

    if audio_format != "flac":
        raise ValueError("WMT19 TTS audio_format currently only supports 'flac'.")
    if pcm_bits not in {16, 24}:
        raise ValueError("WMT19 TTS pcm_bits must be 16 or 24.")
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("WMT19 TTS FLAC encoding requires a waveform view.")
    waveform, sample_rate = value
    tensor = waveform if isinstance(waveform, torch.Tensor) else torch.as_tensor(waveform)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError("WMT19 TTS waveform must have shape [channel, time].")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("WMT19 TTS waveform sample rate must be a positive integer.")

    payload = _flac_bytes(tensor, sample_rate, pcm_bits=pcm_bits)
    if not payload:
        raise RuntimeError("WMT19 TTS FLAC encoder returned an empty payload.")
    return AudioItem(
        views={AudioView.FILE: FileBytes(payload, suffix=".flac")},
        meta=item.meta,
    )


def _flac_bytes(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    pcm_bits: int,
) -> bytes:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "WMT19 TTS FLAC stores require torchaudio with torchcodec support."
        ) from exc

    try:
        with NamedTemporaryFile(suffix=".flac") as output:
            torchaudio.save(
                output.name,
                waveform.detach()
                .to(device="cpu", dtype=torch.float32)
                .clamp(-1.0, 1.0),
                sample_rate,
                channels_first=True,
                format="flac",
                encoding="PCM_S",
                bits_per_sample=pcm_bits,
            )
            output.seek(0)
            return output.read()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "WMT19 TTS FLAC encoding requires a torchaudio backend with "
            "torchcodec FLAC support; install the workspace audio runtime."
        ) from exc


def audio_storage_metric(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    flac_bytes: int,
    pcm_bits: int,
    probe_opus: bool,
    opus_compression_level: float,
) -> dict[str, object]:
    """Return actual FLAC, cheap WAV/raw sizes and an optional Opus probe."""

    value = waveform if isinstance(waveform, torch.Tensor) else torch.as_tensor(waveform)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2:
        raise ValueError("storage telemetry expects waveform shape [channel, time].")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("storage telemetry sample_rate must be a positive integer.")
    if not isinstance(flac_bytes, int) or isinstance(flac_bytes, bool) or flac_bytes < 0:
        raise ValueError("storage telemetry flac_bytes must be a non-negative integer.")
    if pcm_bits not in {16, 24}:
        raise ValueError("storage telemetry pcm_bits must be 16 or 24.")
    if not 0 <= opus_compression_level <= 1:
        raise ValueError("opus_compression_level must be between 0 and 1.")

    channels = int(value.shape[0])
    sample_count = int(value.shape[-1])
    result: dict[str, object] = {
        "channels": channels,
        "sample_count": sample_count,
        "sample_rate": sample_rate,
        "pcm_bits": pcm_bits,
        "waveform_raw_bytes": int(value.numel() * value.element_size()),
        "wav_pcm16_bytes": _WAV_PCM16_HEADER_BYTES + channels * sample_count * 2,
        "wav_pcm_bytes": _WAV_PCM16_HEADER_BYTES
        + channels * sample_count * (pcm_bits // 8),
        "flac_bytes": flac_bytes,
    }
    if not probe_opus:
        return result

    started_at = time.perf_counter()
    try:
        result["ogg_opus_bytes"] = _ogg_opus_bytes(
            value,
            sample_rate,
            compression_level=opus_compression_level,
        )
    except Exception as error:
        result["opus_probe_error"] = f"{type(error).__name__}: {str(error)[:500]}"
    finally:
        result["opus_probe_seconds"] = time.perf_counter() - started_at
    return result


def _ogg_opus_bytes(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    compression_level: float,
) -> int:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError("Ogg/Opus probes require torchaudio.") from exc

    with NamedTemporaryFile(suffix=".ogg") as output:
        torchaudio.save(
            output.name,
            waveform.detach().to(device="cpu", dtype=torch.float32).clamp(-1.0, 1.0),
            sample_rate,
            channels_first=True,
            format="ogg",
            encoding="OPUS",
            compression=compression_level,
        )
        output.seek(0)
        return len(output.read())


@dataclass
class _Series:
    alpha: float
    count: int = 0
    total: float = 0.0
    ema: float | None = None

    def update(self, value: int) -> None:
        if value < 0:
            raise ValueError("storage byte observations must be non-negative.")
        number = float(value)
        self.count += 1
        self.total += number
        self.ema = (
            number if self.ema is None else (self.alpha * number + (1.0 - self.alpha) * self.ema)
        )

    @property
    def mean(self) -> float | None:
        return None if self.count == 0 else self.total / self.count


@dataclass
class _FormatStats:
    alpha: float
    payload: _Series = field(init=False)
    store: _Series = field(init=False)

    def __post_init__(self) -> None:
        self.payload = _Series(self.alpha)
        self.store = _Series(self.alpha)

    def update(self, payload_bytes: int) -> None:
        self.payload.update(payload_bytes)
        self.store.update(_tar_member_bytes(payload_bytes))


@dataclass
class _RoleStats:
    alpha: float
    waveform_raw: _FormatStats = field(init=False)
    wav_pcm: _FormatStats = field(init=False)
    flac: _FormatStats = field(init=False)
    ogg_opus: _FormatStats = field(init=False)

    def __post_init__(self) -> None:
        self.waveform_raw = _FormatStats(self.alpha)
        self.wav_pcm = _FormatStats(self.alpha)
        self.flac = _FormatStats(self.alpha)
        self.ogg_opus = _FormatStats(self.alpha)


class StorageProjectionMonitor:
    """Tail provider metrics and emit global WMT19 storage projections."""

    def __init__(
        self,
        metrics_dir: Path,
        *,
        expected_pairs: int,
        output_dir: Path,
        interval: float,
        ema_alpha: float,
        pcm_bits: int,
        opus_compression_level: float,
        free_space_path: Path | None = None,
    ) -> None:
        if expected_pairs <= 0:
            raise ValueError("expected_pairs must be positive.")
        if interval < 0:
            raise ValueError("storage projection interval must be non-negative.")
        if not 0 < ema_alpha <= 1:
            raise ValueError("storage projection ema_alpha must be in (0, 1].")
        if pcm_bits not in {16, 24}:
            raise ValueError("storage projection pcm_bits must be 16 or 24.")
        if not 0 <= opus_compression_level <= 1:
            raise ValueError("opus_compression_level must be between 0 and 1.")
        self.metrics_dir = metrics_dir
        self.expected_pairs = expected_pairs
        self.output_dir = output_dir
        self.interval = interval
        self.ema_alpha = ema_alpha
        self.pcm_bits = pcm_bits
        self.opus_compression_level = opus_compression_level
        self.free_space_path = free_space_path
        self.report_path = output_dir / "storage_projection.jsonl"
        self._roles = {
            "source": _RoleStats(ema_alpha),
            "target": _RoleStats(ema_alpha),
        }
        self._offsets: dict[Path, int] = {}
        self._observed_pairs = 0
        self._opus_probe_errors = 0
        self._opus_probe_seconds = 0.0
        self._scan_errors: list[str] = []
        self._last_projection: dict[str, object] | None = None
        self._last_emitted_at: float | None = None
        self._last_emitted_pairs = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def start(self) -> None:
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.interval == 0:
            return
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="wmt19-tts-storage-projection",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.refresh(final=True)

    def refresh(self, *, final: bool = False) -> dict[str, object]:
        """Consume newly appended rows and optionally force a report entry."""

        try:
            return self._refresh(final=final)
        except Exception as error:
            with self._lock:
                self._scan_errors.append(f"{type(error).__name__}: {error}")
                projection = self._snapshot(final=final)
                self._last_projection = projection
                return projection

    def summary(self) -> dict[str, object]:
        with self._lock:
            if self._last_projection is not None:
                return dict(self._last_projection)
            return self._snapshot(final=False)

    def _poll_loop(self) -> None:
        poll_interval = min(self.interval, 1.0)
        while not self._stop.wait(poll_interval):
            self.refresh()

    def _refresh(self, *, final: bool) -> dict[str, object]:
        with self._lock:
            rows = self._new_rows()
            rows.sort(key=_row_timestamp)
            for row in rows:
                self._update(row)
            projection = self._snapshot(final=final)
            self._last_projection = projection
            if final or (rows and self._should_emit()):
                self._emit(projection)
            return projection

    def _new_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for path in sorted(self.metrics_dir.glob("provider_*.jsonl")):
            offset = self._offsets.get(path, 0)
            try:
                if path.stat().st_size < offset:
                    offset = 0
                with path.open(encoding="utf-8") as handle:
                    handle.seek(offset)
                    while True:
                        position = handle.tell()
                        line = handle.readline()
                        if not line:
                            offset = handle.tell()
                            break
                        if not line.endswith("\n"):
                            offset = position
                            break
                        offset = handle.tell()
                        if not line.strip():
                            continue
                        try:
                            value = json.loads(line)
                        except json.JSONDecodeError as error:
                            self._scan_errors.append(
                                f"{path.name}: {type(error).__name__}: {error}"
                            )
                            continue
                        if isinstance(value, dict):
                            rows.append(value)
                self._offsets[path] = offset
            except (OSError, ValueError) as error:
                self._scan_errors.append(f"{path.name}: {type(error).__name__}: {error}")
        return rows

    def _update(self, row: dict[str, object]) -> None:
        parsed: dict[str, dict[str, int]] = {}
        probe_seconds = 0.0
        probe_errors = 0
        for role in ("source", "target"):
            audio = row.get(f"{role}_audio")
            if not isinstance(audio, dict):
                return
            storage = audio.get("storage")
            if not isinstance(storage, dict):
                return
            waveform_raw = _integer(storage.get("waveform_raw_bytes"))
            wav_pcm = _integer(storage.get("wav_pcm_bytes"))
            flac = _integer(storage.get("flac_bytes"))
            if waveform_raw is None or wav_pcm is None or flac is None:
                return
            values = {
                "waveform_raw": waveform_raw,
                "wav_pcm": wav_pcm,
                "flac": flac,
            }
            ogg_opus = _integer(storage.get("ogg_opus_bytes"))
            if ogg_opus is not None:
                values["ogg_opus"] = ogg_opus
            seconds = _number(storage.get("opus_probe_seconds"))
            if seconds is not None:
                probe_seconds += seconds
            if isinstance(storage.get("opus_probe_error"), str):
                probe_errors += 1
            parsed[role] = values

        for role, values in parsed.items():
            stats = self._roles[role]
            stats.waveform_raw.update(values["waveform_raw"])
            stats.wav_pcm.update(values["wav_pcm"])
            stats.flac.update(values["flac"])
            if "ogg_opus" in values:
                stats.ogg_opus.update(values["ogg_opus"])
        self._observed_pairs += 1
        self._opus_probe_seconds += probe_seconds
        self._opus_probe_errors += probe_errors

    def _snapshot(self, *, final: bool) -> dict[str, object]:
        formats = {
            name: self._format_summary(name)
            for name in ("waveform_raw", "wav_pcm", "flac", "ogg_opus")
        }
        wav = formats["wav_pcm"]
        flac = formats["flac"]
        opus = formats["ogg_opus"]
        comparison = _comparison(wav, flac, opus)
        result: dict[str, object] = {
            "available": self._observed_pairs > 0,
            "final": final,
            "report_path": str(self.report_path),
            "metrics_dir": str(self.metrics_dir),
            "observed_pairs": self._observed_pairs,
            "expected_pairs": self.expected_pairs,
            "observed_audio": self._observed_pairs * 2,
            "expected_audio": self.expected_pairs * 2,
            "remaining_pairs": max(0, self.expected_pairs - self._observed_pairs),
            "confidence": _confidence(self._observed_pairs),
            "ema_alpha": self.ema_alpha,
            "stored_audio_format": "flac",
            "pcm_bits": self.pcm_bits,
            "opus_compression_level": self.opus_compression_level,
            "opus_probe_errors": self._opus_probe_errors,
            "opus_probe_seconds": self._opus_probe_seconds,
            "formats": formats,
            "comparison": comparison,
            "disk": self._disk_summary(formats),
        }
        if self._scan_errors:
            result["errors"] = list(self._scan_errors[-5:])
        return result

    def _format_summary(self, name: str) -> dict[str, object]:
        source = getattr(self._roles["source"], name)
        target = getattr(self._roles["target"], name)
        available = source.payload.ema is not None and target.payload.ema is not None
        result: dict[str, object] = {
            "available": available,
            "observations": source.payload.count + target.payload.count,
            "confidence": _confidence(min(source.payload.count, target.payload.count)),
            "roles": {
                "source": _series_summary(source),
                "target": _series_summary(target),
            },
        }
        if not available:
            return result
        source_ema = source.payload.ema
        target_ema = target.payload.ema
        source_mean = source.payload.mean
        target_mean = target.payload.mean
        if source_ema is None or target_ema is None or source_mean is None or target_mean is None:
            return result

        payload_projection = _project(source.payload, self.expected_pairs) + _project(
            target.payload,
            self.expected_pairs,
        )
        store_projection = _project(source.store, self.expected_pairs) + _project(
            target.store,
            self.expected_pairs,
        )
        mean_payload_projection = _mean_projection(
            source.payload,
            self.expected_pairs,
        ) + _mean_projection(target.payload, self.expected_pairs)
        remaining_pairs = max(0, self.expected_pairs - self._observed_pairs)
        remaining_payload = _remaining(source.payload, remaining_pairs) + _remaining(
            target.payload,
            remaining_pairs,
        )
        remaining_store = _remaining(source.store, remaining_pairs) + _remaining(
            target.store,
            remaining_pairs,
        )
        result.update(
            {
                "ema_bytes_per_audio": (source_ema + target_ema) / 2.0,
                "mean_bytes_per_audio": (source_mean + target_mean) / 2.0,
                "projected_payload_bytes": math.ceil(payload_projection),
                "mean_projected_payload_bytes": math.ceil(mean_payload_projection),
                "projected_store_bytes": math.ceil(store_projection),
                "estimated_remaining_payload_bytes": math.ceil(remaining_payload),
                "estimated_remaining_store_bytes": math.ceil(remaining_store),
            }
        )
        return result

    def _disk_summary(self, formats: dict[str, dict[str, object]]) -> dict[str, object]:
        if self.free_space_path is None:
            return {"available": False, "reason": "free_space_path not configured"}
        try:
            free = shutil.disk_usage(self.free_space_path).free
        except OSError as error:
            return {"available": False, "reason": str(error)}
        estimates: dict[str, object] = {}
        for name, value in formats.items():
            remaining = value.get("estimated_remaining_store_bytes")
            if isinstance(remaining, int):
                estimates[name] = {
                    "estimated_remaining_bytes": remaining,
                    "fits": remaining <= free,
                    "headroom_bytes": free - remaining,
                }
        return {
            "available": True,
            "path": str(self.free_space_path),
            "free_bytes": free,
            "formats": estimates,
        }

    def _should_emit(self) -> bool:
        now = time.monotonic()
        crossed_milestone = any(
            self._last_emitted_pairs < milestone <= self._observed_pairs
            for milestone in _MILESTONES
        )
        interval_elapsed = (
            self._last_emitted_at is None or now - self._last_emitted_at >= self.interval
        )
        return crossed_milestone or interval_elapsed

    def _emit(self, projection: dict[str, object]) -> None:
        row = {"timestamp_unix": time.time(), **projection}
        with self.report_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        print(_format_log_line(projection), file=sys.stdout, flush=True)
        self._last_emitted_at = time.monotonic()
        self._last_emitted_pairs = self._observed_pairs


@contextmanager
def storage_monitor(
    metrics_dir: Path,
    *,
    expected_pairs: int,
    output_dir: Path,
    interval: float,
    ema_alpha: float,
    pcm_bits: int,
    opus_compression_level: float,
    free_space_path: Path | None = None,
) -> Iterator[StorageProjectionMonitor]:
    monitor = StorageProjectionMonitor(
        metrics_dir,
        expected_pairs=expected_pairs,
        output_dir=output_dir,
        interval=interval,
        ema_alpha=ema_alpha,
        pcm_bits=pcm_bits,
        opus_compression_level=opus_compression_level,
        free_space_path=free_space_path,
    )
    monitor.start()
    try:
        yield monitor
    finally:
        monitor.stop()


def _series_summary(stats: _FormatStats) -> dict[str, object]:
    return {
        "observations": stats.payload.count,
        "payload_mean_bytes": stats.payload.mean,
        "payload_ema_bytes": stats.payload.ema,
        "store_mean_bytes": stats.store.mean,
        "store_ema_bytes": stats.store.ema,
    }


def _project(series: _Series, expected: int) -> float:
    if series.ema is None:
        return 0.0
    observed = min(series.count, expected)
    return series.total + series.ema * max(0, expected - observed)


def _mean_projection(series: _Series, expected: int) -> float:
    return 0.0 if series.mean is None else series.mean * expected


def _remaining(series: _Series, remaining: int) -> float:
    if series.ema is None:
        return 0.0
    return series.ema * remaining


def _comparison(
    wav: dict[str, object],
    flac: dict[str, object],
    opus: dict[str, object],
) -> dict[str, object]:
    wav_bytes = wav.get("projected_payload_bytes")
    flac_bytes = flac.get("projected_payload_bytes")
    opus_bytes = opus.get("projected_payload_bytes")
    result: dict[str, object] = {"available": False}
    if isinstance(wav_bytes, int) and isinstance(flac_bytes, int) and flac_bytes > 0:
        savings = wav_bytes - flac_bytes
        result.update(
            {
                "available": True,
                "wav_over_flac_ratio": wav_bytes / flac_bytes,
                "flac_savings_bytes": savings,
                "flac_savings_percent": (
                    100.0 * savings / wav_bytes if wav_bytes > 0 else 0.0
                ),
            }
        )
    if isinstance(wav_bytes, int) and isinstance(opus_bytes, int) and opus_bytes > 0:
        savings = wav_bytes - opus_bytes
        result.update(
            {
                "available": True,
                "wav_over_opus_ratio": wav_bytes / opus_bytes,
                "opus_savings_bytes": savings,
                "opus_savings_percent": (
                    100.0 * savings / wav_bytes if wav_bytes > 0 else 0.0
                ),
            }
        )
    if isinstance(flac_bytes, int) and isinstance(opus_bytes, int) and opus_bytes > 0:
        result["flac_over_opus_ratio"] = flac_bytes / opus_bytes
    return result


def _format_log_line(projection: dict[str, object]) -> str:
    formats = projection.get("formats")
    if not isinstance(formats, dict):
        return "WMT19 TTS storage: projection unavailable"
    parts = [
        "WMT19 TTS storage",
        f"pairs={projection.get('observed_pairs')}/{projection.get('expected_pairs')}",
        f"stored=flac/pcm{projection.get('pcm_bits')}",
    ]
    for name, label in (
        ("waveform_raw", "raw"),
        ("wav_pcm", f"wav{projection.get('pcm_bits')}"),
        ("flac", "flac"),
        ("ogg_opus", "opus"),
    ):
        value = formats.get(name)
        projected = value.get("projected_store_bytes") if isinstance(value, dict) else None
        if isinstance(projected, int):
            parts.append(f"{label}~{_human_bytes(projected)}")
    comparison = projection.get("comparison")
    if isinstance(comparison, dict):
        ratio = comparison.get("wav_over_flac_ratio")
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            parts.append(f"wav/flac={float(ratio):.1f}x")
        ratio = comparison.get("wav_over_opus_ratio")
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            parts.append(f"wav/opus={float(ratio):.1f}x")
    disk = projection.get("disk")
    if isinstance(disk, dict):
        free = disk.get("free_bytes")
        if isinstance(free, int):
            parts.append(f"free={_human_bytes(free)}")
    if projection.get("opus_probe_errors"):
        parts.append(f"opus_probe_errors={projection['opus_probe_errors']}")
    return " | ".join(parts)


def _human_bytes(value: int) -> str:
    number = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if abs(number) < 1024.0 or unit == "PiB":
            return f"{number:.1f}{unit}"
        number /= 1024.0
    return f"{number:.1f}PiB"


def _tar_member_bytes(payload_bytes: int) -> int:
    blocks = (payload_bytes + _TAR_BLOCK_BYTES - 1) // _TAR_BLOCK_BYTES
    return _TAR_MEMBER_HEADER_BYTES + blocks * _TAR_BLOCK_BYTES


def _row_timestamp(row: dict[str, object]) -> float:
    value = _number(row.get("ended_at_unix"))
    return 0.0 if value is None else value


def _integer(value: object) -> int | None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _confidence(observed_pairs: int) -> str:
    if observed_pairs < 8:
        return "cold_start"
    if observed_pairs < 32:
        return "warming"
    return "stable"


__all__ = [
    "StorageProjectionMonitor",
    "audio_storage_metric",
    "storage_monitor",
]
