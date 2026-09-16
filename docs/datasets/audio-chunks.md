# Bounded canonical audio chunks

Implementation plan approved by the AnyCodec user on 2026-09-16.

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
