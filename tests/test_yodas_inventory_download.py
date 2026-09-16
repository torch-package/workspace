"""Transport recovery and immutable-cache boundaries for YODAS inventory."""

from __future__ import annotations

from pathlib import Path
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


def _http_error(status: int) -> HfHubHTTPError:
    response = Response()
    response.status_code = status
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
