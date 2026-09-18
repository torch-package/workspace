# Bounded canonical audio chunks

Implementation plan approved by the AnyCodec user on 2026-09-16.

On 2026-09-18 the user additionally approved a separate, explicit training
selection excluding measured 16kHz waveforms shorter than400 samples (25ms).
Exactly400 samples remain eligible. Source data and its complete audit must
remain unchanged; this does not authorize decoder-error suppression, padding
or cropping. Implementation must bind the selected order/costs and policy into
the training identity and rolling cursor, without training-start corpus scans.
The explicit view is implemented below; real-source remote acceptance is still
required before training uses it.

Workspace owns the prepared audio-chunk loading entrance and source-specific
production workflow. AnyDataset owns canonical store writing, stable sample IDs,
cost planning and VirtualDisk storage; consumers own training cursors and rotation.
Workspace must not import AnyCodec.

The first acceptance uses a bounded authorized source selection, precomputed
duration costs and an immutable selection identity. Preparation runs outside the
training process and publishes a complete canonical store plus cost metadata.
Opening a prepared chunk must not decode audio or scan the complete corpus.
Common Voice can certify the pipeline, not the LongCat-scale data target.

Use only the canonical dependency checkout. Preserve unrelated local edits;
publish code by Git before remote acceptance. A failed producer or altered
selection must be explicit, and partial output must never become consumer-visible.

## Implemented bounded store path

For a bounded natural-speech acceptance source, the same workflow provides
`import-common-voice --start 0 --rows 384 --language zh-CN --output-dir <new-store>`.
It uses `CommonVoice.freeze().load()` and an upstream ordered selection, decodes
only those rows, preserves their IDs, and measures normalized waveform durations.
The one-time source TSV index preparation can scan metadata; its latency is logged
separately. It is not a complete-corpus import or raw YODAS implementation. The
result can then be planned/rotated with the commands below. No waveform clipping
or synthetic substitution is used.

`zhuyin.datasets.audio_chunks.AudioChunks(root).load()` returns an opened
AnyDataset, a precomputed duration sidecar, measured unique hours, sample rate,
selection SHA and receipt identity. It does not import a trainer. It checks
chunk-local metadata/IDs, never source audio. Default root is the logical
`datasets_home()/audio_chunks/current`; explicit roots identify one leased chunk.

The producer workflow is `scripts/anydataset_store/audio_chunks.py`. Its first
source is an existing sealed canonical audio store with complete logical
provenance and positive duration metadata. Source payload may be waveform or
an audio-file view supported by AnyDataset morphology. Raw YODAS archive ingestion
is **not implemented here**; VirtualDisk capacity does not certify that path or
the 500k-hour inventory.

After sourcing workspace `jobs/env.sh`, plan only the next bounded range:

```bash
python scripts/anydataset_store/audio_chunks.py plan \
  --source /path/to/canonical-source --selection /path/to/selections/chunk-000.json \
  --start 0 --rows 1024
python scripts/anydataset_store/audio_chunks.py produce \
  --selections /path/to/selections --chunk-id chunk-000 --output-dir /path/to/empty-staging
```

The second command is also the VirtualDisk producer command; the coordinator
supplies its last two arguments. It uses public DatasetWriter and OrderedIndexView,
normalizes to mono 16 kHz by default, preserves sample IDs and measures duration
from the normalized waveform. A mismatch rejects production. A source metadata
duration is projected onto the target sample clock when planning; rounded or
inaccurate source durations must be repaired upstream, not silently accepted.

`selection.json` is the immutable pre-production key; it pins source universe,
indices, IDs, expected target-clock durations and normalization. `receipt.json`
is published last, after canonical store and duration sidecar completion. It binds
actual waveform/ID content digest, store identity and sidecar hash. The consumer
verifies store lineage/IDs and costs, but does **not** rehash every audio payload;
this is not adversarial corruption detection. VirtualDisk owns atomic slot
visibility and leases. Failed staging has no receipt and cannot be loaded.

Preparation is a separate process and logs per 100 rows and total wall time.
Plan/open work is bounded by chunk metadata, not the corpus, but remains O(chunk
rows); waveform decode/write and per-chunk process startup are real overhead.
The initial producer is serial; throughput and a suitable chunk size still need
target-host profiling before longrun use. No extra staging or lease manager is
introduced on top of VirtualDisk.

Local tests: seven cases cover waveform/ID/cost roundtrip, metadata-only open,
bounded planning, incomplete/mismatched chunks and failed production. AnyCodec
additionally tests a subprocess producer, five real-store chunks, partial resume,
and append-only publication. The source waveforms in these tests are synthetic;
natural-audio and formal GPU acceptance remain open. See
`anycodec/docs/experiments/schedules/025-rolling-resume.md`.

## Optional persistent process

`zhuyin.datasets.audio_chunks.Producer(command, timeout_seconds=3600)` is a lazy
process client. Configure its command as Python plus this workflow's `serve
--selections <path>` action; the client supplies a private inherited descriptor.
The existing `produce` CLI remains the one-shot baseline. Call the client with
`(chunk_id, empty_staging_path)` and close it before joining pending VirtualDisk
prefetch. It structurally implements AnyTrain's managed service lifecycle; the
resource loader itself still never launches preparation.

One request may be in flight. Only imports/process are reused: source and output
dataset handles close before each success response, including on exceptions.
Each request reopens the sealed source and verifies identity/IDs. No decoded
payload crosses IPC, no persistent source cache, no trainer imports and no new
slot or GC owner. A deadline covers response framing as well as production;
errors/EOF/timeout close permanently, without retry. Parent-pipe EOF terminates
the child even during a blocked read; POSIX `pass_fds` is required. The command
must be this serial workflow, which starts no descendant producer processes.

Close terminates/reaps the owned child before the caller joins prefetch. Only
unpublished slot staging can be interrupted: the child never holds VirtualDisk's
ready-publication lock; that transition happens in the parent after success.
If interrupted after receipt creation but before acknowledgement, the chunk is
still not ready. VirtualDisk owns abandoned staging: callback failure resets it
to empty, the next stage clears it, and startup recovers orphaned staging under
its exclusive lease. No retry-delete or extra temporary payload tree is added.
Normal per-chunk output close is separately covered by five real-store ring
rotations in AnyCodec; parent crash recovery beyond this child lifetime is not
certified by the producer tests.

Source reopen, canonical write/fsync and metadata checks remain genuine costs.
026 compares process reuse first, then first64/later128-row chunks at identical
source coverage. It does not certify raw YODAS ingestion or LongCat scale.

CPU-only preparation commands (`produce`, `serve`, `import-common-voice`) now
default to `--torch-threads 1`; override explicitly for a different measured
workload. This only configures the workflow-owned process. Calling `produce()`
as a library, opening a resource, and generic AnyDataset collates do not mutate
global thread settings. Fudan144 defaults to64 Torch threads, which was much
slower for tiny waveform pad/copy operations: an identical64-row fixture took
4.49/4.72s to prepare versus0.97/0.78s with one thread; receipts match exactly.
This is not a universal compute-model thread policy. Loader/runtime CPU threads
must be separately selected by their owning entry point. See AnyCodec result027.

## Explicit minimum-length training view

`AudioChunks(root).load(minimum_samples=400)` opens a pre-published training view;
omitting the argument still opens **all** raw rows. It never creates or filters
the view while loading. The requested minimum must exactly match its policy.
The selected dataset is AnyDataset's `OrderedIndexView`; no waveforms are copied.
Its duration path, identity, selection SHA and measured hours all describe the
selected order. Source receipt/store/audit identity remains unchanged.

The producer can opt in with `produce --minimum-samples 400` or
`serve --minimum-samples 400`; YODAS's archive workflow accepts the same flag.
It first finishes the complete raw chunk, then adds `training-durations.npy`
and finally `training.json` **beside** the store, before the existing VirtualDisk
ready transition. A raw receipt can exist in failed staging; it does not make
that staging ready. All-short chunks fail the operation, not silently skip to
the next chunk; original source audit remains intact.

For a sealed offline chunk (or while still holding producer staging protection),
the metadata-only workflow can create the view and a durable feed-manifest copy:

```bash
python scripts/anydataset_store/audio_chunks.py select \
  --chunk /path/to/stable-chunk --minimum-samples 400 \
  --manifest /path/to/training-manifests/chunk-000.json
```

Stop consumers/rotation and hold the existing protection for the operation;
this CLI does not acquire leases and must not mutate live ready slots. Feed
copies belong outside the rotating slots and must be named with their chunk ID.
Only identical retries are accepted; a different policy needs a fresh staging
artifact and explicit feed identity, not an overwrite or cursor migration.

Manifest v1 kind `audio-minimum-samples` means inclusive integer minimum on
normalized **mono waveform samples**, at the recorded sample rate. Source
durations must exactly round-trip from integer sample counts; approximate
sidecar estimates are rejected. The manifest binds raw receipt/selection hashes,
original source universe, ordered store-local indices/stable IDs/integer samples,
every excluded row and its closed `below_minimum_samples` reason, complete source
row/sample totals, and the selected duration hash. It contains no runtime path
or timestamp. Source = selected + excluded is checked without gaps/duplicates.

Loading checks hashes, source/policy identity, ID/cost projection and exclusions
using bounded chunk metadata only. This remains O(chunk rows), with extra small
metadata reads/hashes; it is not zero-cost and not a corpus scan. Opened metadata
arrays do not retain mmap handles. Cost sorting/batch packing remains upstream.
Deleting derived view files invalidates the training view, not the raw chunk;
regeneration is an offline producer action and must match the committed hash.

The downstream rolling feed/checkpoint must commit **training.json's** hash,
selected rows and selected hours, never the source selection hash/count.
AnyCodec's `chunk_feed.py --training` and `data=rolling_selected` implement this
choice; its validation resource is not automatically filtered. Local tests cover
boundary/partition/source immutability, exact costs, unknown-error failure,
deterministic regeneration, typed policy drift and all-short publication refusal.
No Fudan throughput or full-data acceptance is implied by those fixture tests.

## Finite raw-YODAS persistent supply gate

The existing `scripts.yodas.audio_chunks` CLI accepts repeated `--archive` and
matching repeated `--sidecar` arguments with `--external-consumer`,
`--minimum-samples 400`, `--manifests <durable-directory>` and explicit
`--consumer-timeout-seconds`. This is a bounded workflow experiment, not a new
public dataset format or training-managed service. The ordinary one-archive
`--rounds` mode remains independent; external mode requires rounds1, unique
archives, one producer, one consumer and a fresh ring.

One process calls `stage_archive` for each requested source. All raw/Arrow/store
handles still close through the original upstream staging context before ready.
The complete measured training manifest is copied byte-for-byte outside the
ring, named `<chunk_id>.json`, before staging exits. It is only a durable copy,
not an independent ready marker. A failed close/quota check can leave an orphan
copy which consumers must ignore. Different existing bytes are an error.

The producer **never rotates** in this mode. Between stages it waits for the
previous ID to become active at the next exact generation, with no held slot
lease or state lock. Consumer rotation releases backpressure; read leases on
the active chunk do not stop staging the next. Unexpected generations or ready
IDs fail closed. No directory listing discovers work. The consumer owns its
explicit order, compares durable and chunk-local manifest bytes after matching
ready, publishes its existing feed, then leases/reads through the coordinator.

Run both processes under an external job time bound; producer wait timeout,
consumer starvation timeout and source/decode failure are distinct failures.
The final producer can exit once its final chunk is ready, before final
consumption. A successful producer exit alone is not a completed supply gate.
No automatic restart, extra cleanup manager, multi-producer claim, cooperative
training cancellation or crash-resume certification is added. Upstream leases,
atomic state replacement and abandoned-staging recovery remain the sole owners;
the bounded experiment uses a new ring on failure rather than claiming resume.
Single-owner launch/preflight is a requirement, not a concurrency proof against
another supervisor using the same ring. Reports expose one PID, per-stage time,
consumer-backpressure wait and the existing write/prepare/cleanup phases;
launcher-to-runtime-ready startup must be recorded separately.
