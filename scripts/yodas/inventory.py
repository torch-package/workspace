"""Build a pinned, metadata-only YODAS archive inventory.

The workflow enumerates the repository once through AnyDataset, downloads only
duration sidecars through the resumable Hugging Face cache, and atomically
publishes per-archive rows/hours/checksums. Audio archives are never fetched.
Text-sidecar presence is reported as archive-level CTC eligibility; transcript
contents are not downloaded or validated by this inventory stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

from anydataset.presets import YODASArchive, YODASCatalog
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from scripts._io import write_json
from zhuyin.datasets.yodas import DEFAULT_REVISION, YODAS
from zhuyin.env import datasets_home


@dataclass(frozen=True)
class InventoryResult:
    """Published inventory location, digest, and in-memory report."""

    path: Path
    sha256: str
    report: Mapping[str, Any]


@dataclass(frozen=True)
class _DurationSummary:
    archive_id: str
    sidecar_rows: int
    rows: int
    invalid_sample_ids: tuple[str, ...]
    seconds: Decimal
    size_bytes: int
    sha256: str


class _RateLimiter:
    """Pace SDK starts and share HTTP cooldowns within one inventory process."""

    def __init__(self, requests_per_second: float) -> None:
        if not math.isfinite(requests_per_second) or requests_per_second <= 0:
            raise ValueError("YODAS requests_per_second must be finite and positive.")
        self._interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._next_start = 0.0

    def wait(self) -> None:
        # Do not reserve future starts: a later 429 must delay sleeping workers too.
        while True:
            with self._lock:
                now = time.monotonic()
                delay = self._next_start - now
                if delay <= 0:
                    self._next_start = now + self._interval
                    return
            time.sleep(min(delay, 60.0))

    def defer(self, seconds: float) -> None:
        with self._lock:
            self._next_start = max(self._next_start, time.monotonic() + seconds)


def produce(
    *,
    resource: YODAS | None = None,
    output: str | Path | None = None,
    cache_dir: str | Path | None = None,
    workers: int = 4,
    requests_per_second: float = 1.0,
    archive_limit: int | None = None,
    progress_every: int = 100,
) -> InventoryResult:
    """Download selected duration sidecars and atomically publish inventory JSON."""

    selected = YODAS() if resource is None else resource
    catalog = _request(
        selected.catalog,
        limiter=_RateLimiter(requests_per_second),
        label="catalog",
    )
    report = create_inventory(
        catalog,
        selection=_selection(selected),
        cache_dir=None if cache_dir is None else Path(cache_dir),
        workers=workers,
        requests_per_second=requests_per_second,
        archive_limit=archive_limit,
        progress=_progress(progress_every),
    )
    path = (
        default_output(selected, archive_limit=archive_limit)
        if output is None
        else Path(output).expanduser()
    )
    write_json(path, report)
    return InventoryResult(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        report=report,
    )


def create_inventory(
    catalog: YODASCatalog,
    *,
    selection: Mapping[str, Any],
    cache_dir: Path | None = None,
    workers: int = 4,
    requests_per_second: float = 1.0,
    archive_limit: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Create the deterministic JSON payload from one resolved catalog."""

    if not isinstance(workers, int) or isinstance(workers, bool) or workers <= 0:
        raise ValueError("YODAS inventory workers must be a positive integer.")
    if archive_limit is not None and (
        not isinstance(archive_limit, int)
        or isinstance(archive_limit, bool)
        or archive_limit <= 0
    ):
        raise ValueError("YODAS inventory archive_limit must be a positive integer.")
    archives = catalog.archives
    selected = archives if archive_limit is None else archives[:archive_limit]
    if not selected:
        raise ValueError("YODAS inventory selection must contain at least one archive.")
    complete = len(selected) == len(archives)
    summaries = _duration_summaries(
        selected,
        repository=catalog.repository,
        revision=catalog.resolved_revision,
        cache_dir=cache_dir,
        workers=workers,
        requests_per_second=requests_per_second,
        progress=progress,
    )
    rows = tuple(
        _archive_row(archive, summary)
        for archive, summary in zip(selected, summaries, strict=True)
    )
    return {
        "schema_version": 2,
        "dataset": "YODAS",
        "source": {
            "repository": catalog.repository,
            "requested_revision": catalog.requested_revision,
            "resolved_revision": catalog.resolved_revision,
            "license": catalog.license,
        },
        "selection": dict(selection),
        "selection_complete": complete,
        "catalog_archive_count": len(archives),
        "inventoried_archive_count": len(rows),
        "duration_cache": {
            "backend": "huggingface_hub",
            "resumable": True,
        },
        "coverage": {
            "acoustic": _coverage(rows),
            "ctc_archive_sidecar": _coverage(
                tuple(row for row in rows if row["text_path"] is not None)
            ),
        },
        "archives": list(rows),
    }


def default_output(resource: YODAS, *, archive_limit: int | None = None) -> Path:
    """Return the stable inventory path for one logical selection."""

    identity = hashlib.sha256(
        json.dumps(
            _selection(resource),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    name = "inventory.json" if archive_limit is None else f"inventory.limit-{archive_limit}.json"
    return datasets_home() / "yodas" / "inventory" / resource.revision / identity / name


def _selection(resource: YODAS) -> dict[str, Any]:
    subset = resource.subset
    return {
        "split": resource.split,
        "languages": list(resource.languages),
        "subset": list(subset) if isinstance(subset, tuple) else subset,
        "caption": resource.caption,
    }


def _duration_summaries(
    archives: Sequence[YODASArchive],
    *,
    repository: str,
    revision: str,
    cache_dir: Path | None,
    workers: int,
    requests_per_second: float,
    progress: Callable[[int, int], None] | None,
) -> tuple[_DurationSummary, ...]:
    limiter = _RateLimiter(requests_per_second)
    inspect = partial(
        _inspect_duration,
        repository=repository,
        revision=revision,
        cache_dir=cache_dir,
        limiter=limiter,
    )
    total = len(archives)
    if workers == 1:
        serial_summaries: list[_DurationSummary] = []
        for completed, archive in enumerate(archives, start=1):
            serial_summaries.append(inspect(archive))
            if progress is not None:
                progress(completed, total)
        return tuple(serial_summaries)

    summaries: list[_DurationSummary | None] = [None] * total
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="yodas-duration") as pool:
        source = iter(enumerate(archives))
        pending: dict[Future[_DurationSummary], int] = {}

        def submit() -> bool:
            try:
                index, archive = next(source)
            except StopIteration:
                return False
            pending[pool.submit(inspect, archive)] = index
            return True

        for _ in range(min(total, workers * 2)):
            submit()
        completed = 0
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    summaries[index] = future.result()
                    completed += 1
                    if progress is not None:
                        progress(completed, total)
                    submit()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if any(summary is None for summary in summaries):
        raise RuntimeError("YODAS duration inventory did not cover every archive.")
    return tuple(cast(_DurationSummary, summary) for summary in summaries)


def _inspect_duration(
    archive: YODASArchive,
    *,
    repository: str,
    revision: str,
    cache_dir: Path | None,
    limiter: _RateLimiter,
) -> _DurationSummary:
    local_path = _download_file(
        repository=repository,
        revision=revision,
        filename=archive.duration_path,
        cache_dir=cache_dir,
        limiter=limiter,
    )
    payload = Path(local_path).read_bytes()
    sidecar_rows, rows, invalid_sample_ids, seconds = _parse_duration(
        payload, archive.duration_path
    )
    return _DurationSummary(
        archive_id=archive.archive_id,
        sidecar_rows=sidecar_rows,
        rows=rows,
        invalid_sample_ids=invalid_sample_ids,
        seconds=seconds,
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _download_file(
    *,
    repository: str,
    revision: str,
    filename: str,
    cache_dir: Path | None,
    limiter: _RateLimiter,
) -> str:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    kwargs: dict[str, Any] = {
        "repo_id": repository,
        "repo_type": "dataset",
        "revision": revision,
        "filename": filename,
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    # Only immutable snapshots may bypass resolution and network rate limiting.
    if len(revision) == 40 and all(char in "0123456789abcdef" for char in revision):
        cached = try_to_load_from_cache(**kwargs)
        if isinstance(cached, str):
            return cached
    return _request(partial(hf_hub_download, **kwargs), limiter=limiter, label=filename)


def _request[T](call: Callable[[], T], *, limiter: _RateLimiter, label: str) -> T:
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

    for attempt in range(1, 13):
        limiter.wait()
        try:
            return call()
        except (
            HfHubHTTPError,
            LocalEntryNotFoundError,
            ChunkedEncodingError,
            ConnectionError,
            Timeout,
        ) as error:
            retryable = _transient_download_error(error)
            if retryable is None:
                raise
            delay = _retry_delay(retryable, attempt=attempt, filename=label)
            if delay is None:
                raise RuntimeError("transient download error has no retry delay") from retryable
            response = retryable.response if isinstance(retryable, HfHubHTTPError) else None
            status = response.status_code if response is not None else "transport"
            shared = response is not None and (
                status == 429 or (status == 503 and "Retry-After" in response.headers)
            )
            if shared:
                # Even the final failed attempt must hold back sibling workers.
                limiter.defer(delay)
            print(
                "yodas_inventory_retry "
                f"filename={label} status={status} error={type(retryable).__name__} "
                f"attempt={attempt} delay_seconds={delay:.3f} "
                f"scope={'shared' if shared else 'worker'} exhausted={attempt == 12}",
                flush=True,
            )
            if attempt == 12:
                raise
            if not shared:
                time.sleep(delay)
    raise RuntimeError("unreachable YODAS download retry state")


def _retry_delay(
    error: BaseException,
    *,
    attempt: int,
    filename: str,
) -> float | None:
    retryable = _transient_download_error(error)
    if retryable is None:
        return None
    response = retryable.response if isinstance(retryable, HfHubHTTPError) else None
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after is not None:
        try:
            parsed = float(retry_after)
        except ValueError:
            try:
                date = parsedate_to_datetime(retry_after)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=UTC)
                now = time.time()
                server_date = response.headers.get("Date") if response is not None else None
                if server_date is not None:
                    try:
                        server = parsedate_to_datetime(server_date)
                        if server.tzinfo is None:
                            server = server.replace(tzinfo=UTC)
                        now = server.timestamp()
                    except (ValueError, TypeError, OverflowError):
                        pass  # An invalid server clock leaves the local-clock estimate.
                parsed = max(0.0, date.timestamp() - now)
            except (ValueError, TypeError, OverflowError):
                parsed = -1.0
        if math.isfinite(parsed) and parsed >= 0:
            return parsed
    base = min(2.0 ** (attempt - 1), 30.0)
    jitter = int(hashlib.sha256(filename.encode("utf-8")).hexdigest()[:4], 16)
    return base + base * 0.25 * jitter / 0xFFFF


def _transient_download_error(error: BaseException) -> BaseException | None:
    from requests.exceptions import ChunkedEncodingError, ConnectionError, SSLError, Timeout

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SSLError):
            return None
        if isinstance(current, HfHubHTTPError):
            response = current.response
            if response is not None:
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    return current
                # An actual HTTP response is authoritative, but Hub cache-miss
                # wrappers without a response must still expose their cause.
                return None
        if isinstance(current, (ChunkedEncodingError, ConnectionError, Timeout)):
            return current
        current = current.__cause__ or current.__context__
    return None


def _parse_duration(
    payload: bytes,
    filename: str,
) -> tuple[int, int, tuple[str, ...], Decimal]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"YODAS duration sidecar is not UTF-8: {filename}.") from exc
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"YODAS duration sidecar is empty: {filename}.")
    sample_ids: set[str] = set()
    invalid_sample_ids: list[str] = []
    seconds = Decimal(0)
    for line_number, line in enumerate(lines, start=1):
        fields = line.rsplit(maxsplit=1)
        if len(fields) != 2 or not fields[0]:
            raise ValueError(
                f"Malformed YODAS duration row at {filename}:{line_number}."
            )
        sample_id, raw_duration = fields
        if sample_id in sample_ids:
            raise ValueError(
                f"Duplicate YODAS sample id {sample_id!r} in {filename}."
            )
        try:
            duration = Decimal(raw_duration)
        except InvalidOperation as exc:
            raise ValueError(
                f"Invalid YODAS duration at {filename}:{line_number}."
            ) from exc
        if not duration.is_finite():
            raise ValueError(
                f"YODAS duration must be finite at {filename}:{line_number}."
            )
        sample_ids.add(sample_id)
        if duration <= 0:
            invalid_sample_ids.append(sample_id)
        else:
            seconds += duration
    return (
        len(lines),
        len(lines) - len(invalid_sample_ids),
        tuple(invalid_sample_ids),
        seconds,
    )


def _archive_row(
    archive: YODASArchive,
    summary: _DurationSummary,
) -> dict[str, Any]:
    if archive.archive_id != summary.archive_id:
        raise RuntimeError("YODAS duration result order does not match the catalog.")
    return {
        "archive_id": archive.archive_id,
        "language": archive.language,
        "caption": archive.caption,
        "audio_path": archive.audio_path,
        "duration_path": archive.duration_path,
        "duration_bytes": summary.size_bytes,
        "duration_sha256": summary.sha256,
        "sidecar_rows": summary.sidecar_rows,
        "rows": summary.rows,
        "invalid_duration_rows": len(summary.invalid_sample_ids),
        "invalid_duration_sample_ids": list(summary.invalid_sample_ids),
        "seconds": _decimal_text(summary.seconds),
        "hours": _hours_text(summary.seconds),
        "text_path": archive.text_path,
    }


def _coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    seconds = sum((Decimal(str(row["seconds"])) for row in rows), start=Decimal(0))
    return {
        "archives": len(rows),
        "sidecar_rows": sum(int(row["sidecar_rows"]) for row in rows),
        "rows": sum(int(row["rows"]) for row in rows),
        "invalid_duration_rows": sum(
            int(row["invalid_duration_rows"]) for row in rows
        ),
        "seconds": _decimal_text(seconds),
        "hours": _hours_text(seconds),
    }


def _decimal_text(value: Decimal) -> str:
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def _hours_text(seconds: Decimal) -> str:
    return format(seconds / Decimal(3600), ".12f")


def _progress(every: int) -> Callable[[int, int], None]:
    if not isinstance(every, int) or isinstance(every, bool) or every <= 0:
        raise ValueError("YODAS inventory progress_every must be a positive integer.")

    def report(completed: int, total: int) -> None:
        if completed == total or completed % every == 0:
            print(
                f"yodas_inventory_progress completed={completed} total={total}",
                flush=True,
            )

    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    subset: str | tuple[str, ...]
    if args.subset is None:
        subset = "all"
    elif len(args.subset) == 1:
        subset = args.subset[0]
    else:
        subset = tuple(args.subset)
    resource = YODAS(
        languages=tuple(args.language),
        subset=subset,
        caption=args.caption,
        revision=args.revision,
    )
    result = produce(
        resource=resource,
        output=args.output,
        cache_dir=args.cache_dir,
        workers=args.workers,
        requests_per_second=args.requests_per_second,
        archive_limit=args.archive_limit,
        progress_every=args.progress_every,
    )
    print(
        json.dumps(
            {
                "output": str(result.path),
                "sha256": result.sha256,
                "selection_complete": result.report["selection_complete"],
                "coverage": result.report["coverage"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--language", action="append", default=[])
    parser.add_argument("--subset", action="append")
    parser.add_argument("--caption", choices=("all", "manual", "automatic"), default="all")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--workers", type=_positive_int, default=4)
    parser.add_argument("--requests-per-second", type=_positive_float, default=1.0)
    parser.add_argument("--archive-limit", type=_positive_int)
    parser.add_argument("--progress-every", type=_positive_int, default=100)
    return parser.parse_args(argv)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
