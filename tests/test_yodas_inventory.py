from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import huggingface_hub
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from requests import Response

from scripts.yodas import inventory
from zhuyin.datasets.yodas import YODAS

_REVISION = "a" * 40


def _archive(
    archive_id: str,
    *,
    text: bool,
) -> inventory.YODASArchive:
    subset, name = archive_id.split("/")
    return inventory.YODASArchive(
        archive_id=archive_id,
        subset=subset,
        language=subset[:-3],
        caption="manual" if subset[-3] == "0" else "automatic",
        audio_path=f"data/{subset}/audio/{name}.tar.gz",
        duration_path=f"data/{subset}/duration/{name}.txt",
        text_path=f"data/{subset}/text/{name}.txt" if text else None,
    )


def _catalog() -> inventory.YODASCatalog:
    return inventory.YODASCatalog(
        repository="espnet/yodas",
        requested_revision=_REVISION,
        resolved_revision=_REVISION,
        license="cc-by-3.0",
        archives=(
            _archive("en000/00000000", text=True),
            _archive("en100/00000001", text=False),
        ),
    )


def _sidecars(tmp_path: Path) -> dict[str, Path]:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_bytes(b"sample-a 1.00\nsample-b 2.50\n")
    second.write_bytes(b"sample-c 3.50\n")
    return {
        "data/en000/duration/00000000.txt": first,
        "data/en100/duration/00000001.txt": second,
    }


def _hub_metadata(*paths: str, revision: str = _REVISION) -> dict[str, Any]:
    return {
        "sha": revision,
        "card_data": {"license": "cc-by-3.0"},
        "siblings": [{"rfilename": path} for path in paths],
    }


def test_catalog_resolves_snapshot_and_applies_logical_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _hub_metadata(
        "README.md",
        "data/en000/audio/00000000.tar.gz",
        "data/en000/duration/00000000.txt",
        "data/en000/text/00000000.txt",
        "data/en100/audio/00000001.tar.gz",
        "data/en100/duration/00000001.txt",
        "data/zh000/audio/00000002.tar.gz",
        "data/zh000/duration/00000002.txt",
    )
    repo_info = mock.Mock(return_value=metadata)
    monkeypatch.setattr(inventory, "_repo_info", repo_info)

    catalog = inventory._catalog(
        YODAS(languages=("en",), caption="manual", revision=_REVISION)
    )

    repo_info.assert_called_once_with("espnet/yodas", _REVISION)
    assert catalog.resolved_revision == _REVISION
    assert catalog.license == "cc-by-3.0"
    assert catalog.archives == (_archive("en000/00000000", text=True),)


def test_catalog_rejects_pinned_revision_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inventory,
        "_repo_info",
        lambda repository, revision: _hub_metadata(
            "data/en000/audio/00000000.tar.gz",
            "data/en000/duration/00000000.txt",
            revision="b" * 40,
        ),
    )

    with pytest.raises(RuntimeError, match="revision drifted"):
        inventory._catalog(YODAS(revision=_REVISION))


def test_catalog_rejects_unpaired_audio_and_duration_sidecars() -> None:
    with pytest.raises(ValueError, match="not one-to-one"):
        inventory._archives(
            (
                "data/en000/audio/00000000.tar.gz",
                "data/en000/duration/00000001.txt",
            )
        )


def test_produce_writes_atomic_deterministic_acoustic_and_ctc_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _catalog()
    sidecars = _sidecars(tmp_path)
    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(sidecars[kwargs["filename"]])

    monkeypatch.setattr(inventory, "_download_file", download)
    resource = YODAS(languages=("en",), revision=_REVISION)
    output = tmp_path / "inventory" / "yodas.json"
    cache = tmp_path / "hub"
    with mock.patch.object(inventory, "_catalog", return_value=catalog):
        result = inventory.produce(
            resource=resource,
            output=output,
            cache_dir=cache,
            workers=2,
            progress_every=1,
        )

    assert result.path == output
    assert result.sha256 == hashlib.sha256(output.read_bytes()).hexdigest()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == result.report
    assert report["source"] == {
        "repository": "espnet/yodas",
        "requested_revision": _REVISION,
        "resolved_revision": _REVISION,
        "license": "cc-by-3.0",
    }
    assert report["selection"] == {
        "split": "train",
        "languages": ["en"],
        "subset": "all",
        "caption": "all",
    }
    assert report["selection_complete"] is True
    assert report["coverage"] == {
        "acoustic": {
            "archives": 2,
            "sidecar_rows": 3,
            "rows": 3,
            "invalid_duration_rows": 0,
            "seconds": "7",
            "hours": "0.001944444444",
        },
        "ctc_archive_sidecar": {
            "archives": 1,
            "sidecar_rows": 2,
            "rows": 2,
            "invalid_duration_rows": 0,
            "seconds": "3.5",
            "hours": "0.000972222222",
        },
    }
    assert [row["archive_id"] for row in report["archives"]] == [
        "en000/00000000",
        "en100/00000001",
    ]
    assert report["archives"][0]["duration_sha256"] == hashlib.sha256(
        sidecars["data/en000/duration/00000000.txt"].read_bytes()
    ).hexdigest()
    assert report["archives"][0]["invalid_duration_sample_ids"] == []
    assert {call["filename"] for call in calls} == set(sidecars)
    assert all(call["cache_dir"] == cache for call in calls)
    assert all(call["revision"] == _REVISION for call in calls)
    assert all("audio" not in call["filename"] for call in calls)


def test_archive_limit_is_explicitly_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecars = _sidecars(tmp_path)
    monkeypatch.setattr(
        inventory,
        "_download_file",
        lambda **kwargs: str(sidecars[kwargs["filename"]]),
    )

    report = inventory.create_inventory(
        _catalog(),
        selection={"subset": "all"},
        workers=1,
        archive_limit=1,
    )

    assert report["selection_complete"] is False
    assert report["catalog_archive_count"] == 2
    assert report["inventoried_archive_count"] == 1
    assert report["coverage"]["acoustic"]["rows"] == 2


def test_invalid_duration_does_not_replace_existing_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    malformed = tmp_path / "malformed.txt"
    malformed.write_text("sample-a not-a-duration\n", encoding="utf-8")
    monkeypatch.setattr(inventory, "_download_file", lambda **kwargs: str(malformed))
    output = tmp_path / "inventory.json"
    output.write_text('{"state":"previous"}\n', encoding="utf-8")

    with (
        mock.patch.object(inventory, "_catalog", return_value=_catalog()),
        pytest.raises(ValueError, match="Invalid YODAS duration"),
    ):
        inventory.produce(
            resource=YODAS(revision=_REVISION),
            output=output,
            workers=1,
        )

    assert output.read_text(encoding="utf-8") == '{"state":"previous"}\n'


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "empty"),
        (b"missing-duration\n", "Malformed"),
        (b"sample-a NaN\n", "must be finite"),
        (b"sample-a 1\nsample-a 2\n", "Duplicate YODAS sample id"),
    ],
)
def test_duration_parser_fails_closed(payload: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        inventory._parse_duration(payload, "duration.txt")


def test_non_positive_durations_are_explicitly_excluded_from_usable_rows() -> None:
    assert inventory._parse_duration(
        b"zero 0.00\nnegative -1.0\nvalid 2.50\n",
        "duration.txt",
    ) == (3, 1, ("zero", "negative"), Decimal("2.50"))


def test_default_output_separates_selection_and_partial_canary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))
    all_path = inventory.default_output(YODAS(revision=_REVISION))
    english_path = inventory.default_output(
        YODAS(languages=("en",), revision=_REVISION)
    )
    canary_path = inventory.default_output(
        YODAS(revision=_REVISION), archive_limit=1
    )

    assert all_path != english_path
    assert all_path.name == "inventory.json"
    assert canary_path.name == "inventory.limit-1.json"
    assert _REVISION in all_path.parts


def _http_error(status: int, *, retry_after: str | None = None) -> HfHubHTTPError:
    response = Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return HfHubHTTPError(f"status {status}", response=response)


def test_retry_delay_is_limited_to_transient_http_statuses() -> None:
    delay = inventory._retry_delay(
        _http_error(429),
        attempt=1,
        filename="data/en000/duration/00000000.txt",
    )

    assert delay is not None
    assert 1.0 <= delay <= 1.25
    assert inventory._retry_delay(
        _http_error(503, retry_after="7"),
        attempt=4,
        filename="duration.txt",
    ) == 7.0
    assert (
        inventory._retry_delay(
            _http_error(403),
            attempt=1,
            filename="duration.txt",
        )
        is None
    )


def test_download_retries_429_then_returns_cached_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = tmp_path / "duration.txt"
    result.write_text("sample 1\n", encoding="utf-8")
    attempts = 0
    waits = 0
    sleeps: list[float] = []
    cooldowns: list[float] = []

    class Limiter:
        def wait(self) -> None:
            nonlocal waits
            waits += 1

        def defer(self, seconds: float) -> None:
            cooldowns.append(seconds)

    def download(**kwargs: Any) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            try:
                raise _http_error(429, retry_after="0")
            except HfHubHTTPError as cause:
                raise LocalEntryNotFoundError("wrapped transient HEAD failure") from cause
        return str(result)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(inventory.time, "sleep", sleeps.append)

    assert inventory._download_file(
        repository="espnet/yodas",
        revision=_REVISION,
        filename="data/en000/duration/00000000.txt",
        cache_dir=tmp_path / "cache",
        limiter=Limiter(),  # type: ignore[arg-type]
    ) == str(result)
    assert attempts == 2
    assert waits == 2
    assert sleeps == []
    assert cooldowns == [0.0]


def test_cli_defaults_bound_mirror_request_amplification() -> None:
    args = inventory._parse_args([])

    assert args.workers == 4
    assert args.requests_per_second == 1.0
