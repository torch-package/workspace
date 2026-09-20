# YODAS metadata inventory

`zhuyin.datasets.yodas.YODAS` is the pinned workspace entrance for the public
`espnet/yodas` broad-speech corpus. AnyDataset owns lazy WebDataset selection
and canonical audio mapping; the workspace inventory workflow owns Hub metadata
discovery, the durable report, and cache policy used by training orchestration.

The default revision is
`52c5a1b9730a136bfd7c4513d4962c70d4e50530` (`cc-by-3.0`). A real Hub catalog
check on 2026-09-15 found 33,041 audio/duration pairs in 172 subsets and 107
languages. It found 33,019 text sidecars and 22 audio archives without text.
The upstream project reports 149 languages for YODAS overall; the inventory
records the 107 language prefixes actually present in this pinned Hub snapshot
instead of substituting the paper-level number.

## Produce an inventory

Run the location-neutral wrapper after selecting a normal workspace runtime:

```bash
jobs/yodas/inventory.sh
```

The default scans the entire pinned catalog with 4 sidecar workers, globally
limits file-download starts to 1/s, and writes
under:

```text
$STATIC_HOME/datasets/yodas/inventory/<revision>/<selection-id>/inventory.json
```

Useful explicit selections are:

```bash
# One deterministic subset for a bounded integration run.
jobs/yodas/inventory.sh --subset en000

# English manual-caption archives only.
jobs/yodas/inventory.sh --language en --caption manual

# One-archive canary. The report is marked selection_complete=false and uses a
# separate inventory.limit-1.json filename, so it cannot impersonate full data.
jobs/yodas/inventory.sh --subset en000 --archive-limit 1
```

`--language` and `--subset` may be repeated. The upstream preset rejects
ambiguous combinations, such as explicit subsets plus languages. `--output`
and `--cache-dir` override the location-neutral defaults when a staging or
isolated validation path is required. `--requests-per-second` can be lowered
for a stricter mirror limit. One `hf_hub_download` start may produce multiple
HTTP requests (HEAD, redirect, cache resolution, and GET), so this bound is not
raw HTTP QPS. HTTP 429 and HTTP 503 with `Retry-After` defer all workers in this process,
including workers already waiting for a start. Cooldowns extend the shared
deadline by maximum, not by summing waits, and starts remain paced after release.
Numeric and HTTP-date `Retry-After` values are honored without truncating the
server's wait; HTTP dates use a valid response `Date` to avoid client-clock skew,
or the local clock when unavailable. Invalid/missing waits use bounded exponential backoff with stable
jitter. Catalog discovery also uses the bounded retry policy. Already in-flight
requests and SDK-internal retries/redirects cannot be retracted by this gate;
independent inventory processes do not share the cooldown. Keep a single launcher.
The workflow also follows Hugging Face's exception cause chain when a transient
HEAD failure is wrapped as `LocalEntryNotFoundError`; a plain local-miss,
authentication/permission error, 404, or malformed sidecar is not retried.

Interrupted response bodies, connection failures, and timeouts in the requests
transport also retry, including causes wrapped by Hub local-cache errors. TLS
errors fail immediately. Each catalog query or file has at most 12 SDK attempts;
retry logs distinguish HTTP status from transport failure, record the exception
class and delay, and label shared versus worker-local waits and exhaustion.
Transport failures and other 5xx retain worker-local backoff. The final 429/503
cooldown still defers siblings before propagating. An outer job timeout bounds very long server
cooldowns; the workflow must not retry early to fit that wall-clock budget.
Only a completed cache entry at the exact immutable commit bypasses the network
limiter. Mutable revisions, missing entries, and incomplete downloads still use
the bounded download path; every cached payload is parsed and hashed again.

## Storage and resume boundary

The workflow first resolves the repository to an exact commit, then downloads
only `duration/*.txt` through `huggingface_hub`. It never requests
`audio/*.tar.gz` or `text/*.txt`. Hugging Face's content-addressed cache resumes
and reuses each completed sidecar after interruption; the final inventory JSON
is written atomically only after every selected sidecar passes validation.

One sampled duration sidecar is about 401 KB. A conservative full-catalog cache
budget is therefore roughly 10--15 GB, far below the repository's approximately
36.6 TB stored payload but still material enough to place under the shared Hub
cache rather than a small checkout disk. The cache is reconstructible; the
published inventory JSON is the durable, content-addressed training input.

Each schema-v2 archive row records stable paths, language/caption tier,
duration-sidecar bytes and SHA-256, sidecar row count, usable positive-duration
row count, non-positive-duration sample IDs, seconds, hours, and optional text
path. Non-positive rows are not silently counted as trainable data: they remain
auditable in `invalid_duration_sample_ids`, while hours and `rows` include only
positive-duration samples. Malformed, non-numeric, non-finite, duplicate-ID,
or non-UTF-8 sidecars still fail the entire publication. Aggregate coverage is
reported separately as:

- `acoustic`: every validated audio+duration archive;
- `ctc_archive_sidecar`: only archives with a text sidecar.

The CTC number is deliberately archive-level eligibility. This stage does not
download or validate transcript contents, so a later explicit text join must
verify utterance-key coverage before a CTC training manifest is published.

Training jobs consume the frozen JSON and its SHA-256; they do not enumerate a
mutable Hub branch during startup. Cross-source deduplication and the combined
WenetSpeech/WenetSpeech4TTS/GigaSpeech/Emilia/VoxPopuli inventory remain a
separate workspace orchestration stage.
