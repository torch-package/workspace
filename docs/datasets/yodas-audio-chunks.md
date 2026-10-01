# Audited bounded YODAS audio chunks

`python -m scripts.yodas.audio_chunks` consumes one selected archive from a
SHA-pinned schema-v2 inventory and a matching local duration sidecar. It does
not enumerate the Hub or download metadata. Supply `--root`, `--inventory`,
`--inventory-sha256`, `--archive` and `--sidecar`; optional `--sample-rate`
(default 16000), `--slot-bytes` (default 64 MiB for the bounded gate) and
`--rounds` are explicit experiment controls. Run after sourcing `jobs/env.sh`.

By default, only the upstream `EmptyAudio` classification (proven empty PCM) is excluded.
Unknown decode/network/integrity errors abort. Native member keys must exactly
cover sidecar keys after validating the selected archive prefix; duplicate,
missing or extra keys abort. Nonempty silence, short audio and duplicate content
are retained. No crop/pad to metadata duration or generic quality filtering.

Stable IDs bind repository/revision/archive/native key, not row position or a
leased path. Mono waveform normalization uses AnyDataset morphology. Durations
are measured from integer normalized sample counts; metadata estimates and
their delta remain separate in the audit. This is sample-summed audio, not
unique-content hours or recipe eligibility. Existing `unique_hours` fields in
the AudioChunks protocol refer to selected sample coverage, not content dedup.

The deterministic complete audit is content-addressed in VirtualDisk's fixed
metadata slot before ready publication. Repeated imports reuse it; an audit
write/mismatch error aborts publication. A hash-bound audit copy is included
with the chunk receipt, checked without decoding by `AudioChunks.load()`.
Audit selection/policy affects lineage. Operational paths/times do not.
An audit surviving failed later publication records a completed examination,
not proof that a training chunk was committed; the ring ready state is decisive.

The default comparison path retains a normalized canonical store plus a
second AudioChunks store under the same leased staging tree. Both count toward
the slot budget and are reclaimed by the normal ring lifecycle, with no second
cache manager. `active_path/chunk` is the reader entry. Source/Arrow scratch is
closed and reclaimed before commit. This extra copy and the logged preparation,
normalization, audit/copy and cleanup times must be counted in performance work.
Phase quotas are not hard filesystem reservations.

For bounded diagnosis, `--profile` logs aggregate `perf_counter` wall spans,
counts, first-call and maximum-call seconds. It is off by default; logs never
enter the store, audit, receipt, duration file or training manifest. Each log
is emitted only after that workflow succeeds; an `audio-chunk` success is not
proof that the enclosing VirtualDisk stage subsequently committed.

The same flag also enables the public AnyDataset `write(..., profile=True)`
diagnostic on both synchronous writers. Each emits `writer timing:` on the
`anydataset.store.writer` Python logger, tagged by `dataset_id`. Fixed span
paths separate source iteration, serialization, tar append/open/close, manifests,
Parquet flushes, payload index/groups and atomic publication/fsync. Inclusive
and child-subtracted wall seconds are distinct; only complete summaries are
usable for attribution. Failure summaries are explicitly marked as errors,
unlike the success-only workflow summaries above. Profiling remains log-only;
no private AnyDataset implementation is imported by this workflow.

The timing containment is:

```text
yodas.stage
  prepare (selection validation, staging entry, source prepare)
  normalize_store
    store (DatasetWriter construction through write return)
      row: source_read + normalize + row_other
      store_other
    normalize_store_other
  audit_selection (capacity check, first-store identity, audit, selection)
  chunk (entire produce call including its timing-log emission)
    source_setup + store + finalize + source_close + total_other
      store: row + store_other
        row: lookup + payload_normalize + digest + row_other
  verify_manifest (metadata-only load, optional durable manifest)
  cleanup (VirtualDisk exit, source cleanup and ready publication)
```

Sum siblings, never parents plus children. The six top-level stages reconcile
to `stage`; `chunk` also includes call/log overhead beyond `audio-chunk.total`.
Each writer span includes its normal synchronous finalization before `write`
returns. Row spans stop before `yield`, including early iterator close. Source
read contains whatever eager source decode occurs there; `payload_normalize`
contains lazy payload load and morphology together. Neither separates CPU from
I/O. Every residual is uninstrumented orchestration/serialization/indexing/I/O
and instrumentation combined, **not exclusive disk time**. First/max values
describe individual instrumented calls; aggregate minus first gives the
remaining calls, not a proven steady state. Command wall includes imports and
shutdown outside `stage`. Compare profile off/on with matched fresh rings and
cache conditions; enabling diagnostics itself is not a speed optimization.

`produce(..., source_root=..., audit_path=...)` reuses the existing strict
canonical-store producer. A logical canonical source reference can be separated
from its runtime path; source universe and selected IDs are still verified.
No raw Hub archive is treated as a canonical store. The optional audit is copied
and hashed in the final receipt; the YODAS logical reference binds that hash.

Tests: `python -m pytest tests/test_yodas_audio_chunks.py tests/test_audio_chunks.py`.
See AnyCodec experiments 031/032 for approval, real-source evidence and remaining
scale/consumer gates. This command is not a trainer or a full-corpus importer.


## Single-store candidate

`--single-store` writes normalized rows directly into `chunk/store`, then uses the
same workflow `seal()` finalization as the two-store producer. It reuses DatasetWriter,
AudioChunks v1 receipt/selection/training schemas and the existing loader. There is
no intermediate canonical sibling, second waveform read/write, extra cache or new
lease owner. `stage.prepare()` and source cleanup remain unchanged.

The flag adds `production: single-store-v1` to the chunk/audit identity, and uses
`yodas-single-store` / `yodas-empty-pcm-v1:single-store-v1` as store dataset/provider.
The source audit binds that store's universe, so selection, receipt and training
identities are deliberately different. Existing checkpoint/feed identities must not
be remapped. Source-key sample IDs, normalized waveform bytes, measured durations,
rejection evidence and minimum-length eligibility are unchanged. Artifact SHA uses
the same ordered ID/shape/rate/float32-byte digest computed during normalization.
It adds no digest pass to the default two-store path.

In profile logs, `normalize_store.row` additionally includes `digest`;
`chunk` is metadata finalization only and no `audio-chunk` copy timing is emitted.
The historical `chunk_copy_audit_seconds` field remains the inclusive finalization
span for both modes; it must not be interpreted as exclusive copy or I/O time.
Local parity/failure tests pass; target-runtime real-archive performance acceptance
is tracked in AnyCodec experiment054. No production default is changed yet.

## Declared missing source members

For a standalone archive whose pinned tar has been independently shown to lack
known duration-sidecar keys, repeat `--missing-member KEY` for each key (Python:
`stage_archive(..., missing_members=(...))`). This is an exact declaration, not
a general skip-missing switch. Every declared key must be unique and occur in
the frozen sidecar; after complete source iteration, the actual missing set must
equal the declaration. Unexpected missing keys, declared-but-present keys, extra
or duplicate source keys and decode errors still abort publication. The CLI
external-consumer sequence remains strict; this option is single-archive only.

The sorted declaration enters the input identity under policy
`yodas-missing-source-member-v1`, which also retains the proven-empty PCM rule.
It changes chunk, store provenance, audit, receipt and training-view identities.
Valid source sample IDs remain repository/revision/archive/native-key based.
The default policy and artifact identities are unchanged.

The audit keeps `examined`, `retained`, `rejected` and `records` for actually
observed source members. Separate `missing_members` records hold `sidecar_key`,
`reason: missing_source_member_v1` and metadata `estimated_seconds`, bound to
the audit's pinned repository/revision/archive/sidecar identity. They have no
fabricated waveform hash, native path, sample ID or measured frames.
`sidecar_rows = examined + len(missing_members)`; `examined = retained + rejected`.
`missing_estimated_seconds` reports metadata-only missing duration, while
measured hours come solely from retained waveforms. The original inventory and
sidecar remain unchanged. This policy requires caller evidence for declared
missing audio; it does not itself inspect raw tar members or certify full-corpus
coverage.
