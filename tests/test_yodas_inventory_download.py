"""Transport recovery and immutable-cache boundaries for YODAS inventory."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from unittest import mock

import huggingface_hub
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from requests import Response
from requests.exceptions import ChunkedEncodingError, ConnectionError, ReadTimeout, SSLError

from scripts.yodas import inventory

_REVISION = "a" * 40
_FILENAME = "data/en000/duration/00000000.txt"


def _wrapped(error: Exception) -> LocalEntryNotFoundError:
    wrapper = LocalEntryNotFoundError("Hub cache miss after request failed")
    wrapper.__cause__ = error
    return wrapper


def _http_error(status: int, retry_after: str | None = None) -> HfHubHTTPError:
    response = Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return HfHubHTTPError("Hub response", response=response)


@pytest.fixture
def download_mocks(monkeypatch: pytest.MonkeyPatch) -> tuple[mock.Mock, mock.Mock, mock.Mock]:
    download = mock.Mock(return_value="cached-duration.txt")
    cached = mock.Mock(return_value=None)
    sleep = mock.Mock()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cached)
    monkeypatch.setattr(inventory.time, "sleep", sleep)
    return download, cached, sleep


def _download(tmp_path: Path, limiter: mock.Mock, *, revision: str = _REVISION) -> str:
    return inventory._download_file(
        repository="espnet/yodas",
        revision=revision,
        filename=_FILENAME,
        cache_dir=tmp_path / "cache",
        limiter=limiter,
    )


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("kind", [ChunkedEncodingError, ConnectionError, ReadTimeout])
def test_transport_retry_preserves_download_identity(
    tmp_path: Path,
    download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock],
    capsys: pytest.CaptureFixture[str],
    wrapped: bool,
    kind: type[Exception],
) -> None:
    download, cached, sleep = download_mocks
    error = kind("interrupted transfer")
    download.side_effect = [_wrapped(error) if wrapped else error, "cached-duration.txt"]
    limiter = mock.Mock()

    assert _download(tmp_path, limiter) == "cached-duration.txt"
    expected = dict(
        repo_id="espnet/yodas", repo_type="dataset", revision=_REVISION,
        filename=_FILENAME, cache_dir=str(tmp_path / "cache"),
    )
    assert download.call_args_list == [mock.call(**expected)] * 2
    cached.assert_called_once_with(**expected)
    assert limiter.wait.call_count == 2
    assert 1 <= sleep.call_args.args[0] <= 1.25
    assert f"status=transport error={kind.__name__} attempt=1" in capsys.readouterr().out


def test_transport_exhaustion_reraises_without_unbounded_sleep(
    tmp_path: Path, download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock],
) -> None:
    download, _, sleep = download_mocks
    error = ChunkedEncodingError("Response ended prematurely")
    download.side_effect = error
    limiter = mock.Mock()
    with pytest.raises(ChunkedEncodingError) as caught:
        _download(tmp_path, limiter)
    assert caught.value is error
    assert download.call_count == limiter.wait.call_count == 12
    assert sleep.call_count == 11
    assert all(0 < call.args[0] <= 37.5 for call in sleep.call_args_list)


@pytest.mark.parametrize(
    "error", [
        _http_error(401), _http_error(403), _http_error(404),
        LocalEntryNotFoundError("plain local miss"), SSLError("certificate failure"),
        _wrapped(SSLError("certificate failure")), ValueError("malformed input"),
        OSError("disk full"),
    ],
)
def test_permanent_errors_fail_closed(
    tmp_path: Path, download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock], error: Exception,
) -> None:
    download, _, sleep = download_mocks
    download.side_effect = error
    with pytest.raises(type(error)) as caught:
        _download(tmp_path, mock.Mock())
    assert caught.value is error
    assert download.call_count == 1
    sleep.assert_not_called()


def test_http_permission_error_does_not_retry_stale_timeout_context() -> None:
    error = _http_error(403)
    error.__context__ = ReadTimeout("earlier request")
    assert inventory._transient_download_error(error) is None


def test_wrapped_error_cycle_terminates() -> None:
    error = LocalEntryNotFoundError("cycle")
    error.__cause__ = error
    assert inventory._transient_download_error(error) is None


def test_complete_immutable_cache_bypasses_download_and_limiter(
    tmp_path: Path, download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock],
) -> None:
    download, cached, sleep = download_mocks
    cached.return_value = "completed-sidecar.txt"
    limiter = mock.Mock()
    assert _download(tmp_path, limiter) == "completed-sidecar.txt"
    download.assert_not_called()
    limiter.wait.assert_not_called()
    sleep.assert_not_called()


@pytest.mark.parametrize("revision", ["main", "a" * 39, "g" * 40])
def test_mutable_or_invalid_revision_cannot_bypass_resolution(
    tmp_path: Path, download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock], revision: str,
) -> None:
    download, cached, _ = download_mocks
    cached.return_value = "stale-sidecar.txt"
    limiter = mock.Mock()
    assert _download(tmp_path, limiter, revision=revision) == "cached-duration.txt"
    cached.assert_not_called()
    download.assert_called_once()
    limiter.wait.assert_called_once()


def test_negative_cache_entry_does_not_hide_missing_remote_file(
    tmp_path: Path, download_mocks: tuple[mock.Mock, mock.Mock, mock.Mock],
) -> None:
    download, cached, _ = download_mocks
    cached.return_value = huggingface_hub._CACHED_NO_EXIST
    download.side_effect = _http_error(404)
    with pytest.raises(HfHubHTTPError):
        _download(tmp_path, mock.Mock())
    download.assert_called_once()


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_waiting_worker_rechecks_new_shared_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    waiting, release = Event(), Event()

    def sleep(seconds: float) -> None:
        if not waiting.is_set():
            waiting.set()
            assert release.wait(2), "test controller did not release worker"
        clock.sleep(seconds)

    monkeypatch.setattr(inventory, "time", mock.Mock(monotonic=clock.monotonic, sleep=sleep))
    limiter = inventory._RateLimiter(1)
    limiter.wait()
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(limiter.wait)
        try:
            assert waiting.wait(2), "worker did not enter wait"
            limiter.defer(50)
        finally:
            release.set()
        worker.result(timeout=2)
    assert clock.now == 50
    assert clock.sleeps == [1, 49]
    limiter.wait()
    assert clock.now == 51  # The next worker does not burst at cooldown expiry.


def test_cooldowns_extend_by_max_and_do_not_hold_lock_during_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(inventory, "time", clock)
    limiter = inventory._RateLimiter(1)
    limiter.defer(120)
    limiter.defer(50)
    clock.now = 10
    limiter.defer(150)
    limiter.wait()
    assert clock.now == 160
    assert clock.sleeps == [60, 60, 30]
    limiter.wait()
    assert clock.now == 161


@pytest.mark.parametrize("value", ["0", "50", "120", "86400", "1.5"])
def test_numeric_retry_after_is_not_truncated(value: str) -> None:
    assert inventory._retry_delay(
        _http_error(429, value), attempt=1, filename=_FILENAME,
    ) == float(value)


@pytest.mark.parametrize("value", ["NaN", "inf", "-1", "nonsense", ""])
def test_invalid_retry_after_uses_finite_fallback(value: str) -> None:
    delay = inventory._retry_delay(_http_error(429, value), attempt=1, filename=_FILENAME)
    assert delay is not None and 1 <= delay <= 1.25


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("Thu, 17 Sep 2026 00:02:00 GMT", 120), ("Wed, 16 Sep 2026 23:59:00 GMT", 0)],
)
def test_http_date_retry_after_uses_wall_clock(
    monkeypatch: pytest.MonkeyPatch, value: str, seconds: float,
) -> None:
    now = datetime(2026, 9, 17, tzinfo=UTC).timestamp()
    monkeypatch.setattr(inventory, "time", mock.Mock(time=mock.Mock(return_value=now)))
    assert inventory._retry_delay(
        _http_error(503, value), attempt=1, filename=_FILENAME,
    ) == seconds


@pytest.mark.parametrize("server_date", ["Thu, 17 Sep 2026 00:00:00 GMT", "invalid"])
def test_http_date_uses_server_clock_when_valid(
    monkeypatch: pytest.MonkeyPatch, server_date: str,
) -> None:
    # The client clock is ahead of the server by ten minutes.
    now = datetime(2026, 9, 17, 0, 10, tzinfo=UTC).timestamp()
    monkeypatch.setattr(inventory, "time", mock.Mock(time=mock.Mock(return_value=now)))
    error = _http_error(429, "Thu, 17 Sep 2026 00:02:00 GMT")
    assert error.response is not None
    error.response.headers["Date"] = server_date
    assert inventory._retry_delay(error, attempt=1, filename=_FILENAME) == (
        0 if server_date == "invalid" else 120
    )


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_5xx_without_rate_signal_keeps_worker_local_backoff(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    sleep, limiter = mock.Mock(), mock.Mock()
    monkeypatch.setattr(inventory, "time", mock.Mock(sleep=sleep))
    call = mock.Mock(side_effect=[_http_error(status), "ok"])
    assert inventory._request(call, limiter=limiter, label="one-file") == "ok"
    limiter.defer.assert_not_called()
    assert limiter.wait.call_count == 2
    sleep.assert_called_once()


@pytest.mark.parametrize("status", [429, 503])
def test_http_retry_defers_all_starts_without_separate_worker_sleep(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status: int,
) -> None:
    clock = Clock()
    monkeypatch.setattr(inventory, "time", clock)
    limiter = inventory._RateLimiter(1)
    call = mock.Mock(side_effect=[_http_error(status, "120"), "ok"])
    assert inventory._request(call, limiter=limiter, label="catalog") == "ok"
    assert clock.now == 120
    assert clock.sleeps == [60, 60]
    assert "scope=shared exhausted=False" in capsys.readouterr().out


def test_final_http_attempt_still_defers_siblings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clock = Clock()
    monkeypatch.setattr(inventory, "time", clock)
    limiter = inventory._RateLimiter(1)
    error = _http_error(429, "50")
    call = mock.Mock(side_effect=error)
    with pytest.raises(HfHubHTTPError) as caught:
        inventory._request(call, limiter=limiter, label="catalog")
    assert caught.value is error
    assert call.call_count == 12
    assert clock.now == 550
    assert "scope=shared exhausted=True" in capsys.readouterr().out
    assert inventory._request(lambda: "sibling", limiter=limiter, label="other") == "sibling"
    assert clock.now == 600


def test_existing_cache_bypasses_active_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(inventory, "time", clock)
    limiter = inventory._RateLimiter(1)
    limiter.defer(120)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", mock.Mock(return_value="cached"))
    download = mock.Mock(side_effect=AssertionError("cache hit must not use network"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert inventory._download_file(
        repository="espnet/yodas", revision=_REVISION, filename=_FILENAME,
        cache_dir=tmp_path, limiter=limiter,
    ) == "cached"
    assert clock.now == 0 and clock.sleeps == []
    download.assert_not_called()


def test_catalog_failure_cannot_publish_or_start_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "inventory.json"
    output.write_text("previous inventory", encoding="utf-8")
    error = _http_error(429, "50")
    request = mock.Mock(side_effect=error)
    durations = mock.Mock(side_effect=AssertionError("catalog must complete first"))
    monkeypatch.setattr(inventory, "_request", request)
    monkeypatch.setattr(inventory, "_duration_summaries", durations)
    with pytest.raises(HfHubHTTPError) as caught:
        inventory.produce(output=output)
    assert caught.value is error
    request.assert_called_once()
    assert request.call_args.kwargs["label"] == "catalog"
    durations.assert_not_called()
    assert output.read_text(encoding="utf-8") == "previous inventory"
