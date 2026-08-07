# Synthetic S2ST

`zhuyin.datasets.s2st` is the workspace entrance for a continuously growing
synthetic speech-to-speech translation dataset. Its lineage pins the dataset
name, complete translator/TTS profiles, voice mode and speaker seed; ordered
languages, source slots and the current speaker pool advance through
append-only declaration revisions. The lineage is not tied to WMT19 or any
other physical dataset. WMT19 is only one possible monolingual text source.

```python
from zhuyin.datasets.s2st import source

resource = source(
    languages={
        "zh": [{"name": "wmt19-zh", "dataset": "wmt19.zh"}],
        "en": [{"name": "wmt19-en", "dataset": "wmt19.en"}],
    },
    translator="qwen3-0.6b",
    tts="qwen3-customvoice",
    speaker_list=["Vivian", "Ryan"],
    initial_sources=8,
    interval_sources=256,
)

status = resource.status()
dataset = resource.load()
generation = resource.generate()
toy = resource.toy()
```

The same physical dataset may appear more than once. Every declaration must
have a stable unique `name`; each name owns an independent source cursor. The
default resource declares two slots over the same filtered WMT19 zh-en data:
the Chinese slot reads source text and the English slot reads target text.
Existing WMT19 translations are not used as generated targets.

The translator is one universal model for the whole resource. Workspace maps
each declared ISO code to the human-readable language name expected by the
translator. TTS language handling is profile-specific:

- `qwen3-customvoice` currently supports `zh`, `en`, `ja`, `ko`, `de`, `fr`,
  `ru`, `pt`, `es` and `it`; workspace maps them to Qwen's language names and
  `source()` rejects any other declared language before generation starts.
- `moss-tts-v1.5` does not receive an explicit `language` option; workspace
  passes only the text and reference-audio condition required by that backend.

## Voice modes

One TTS model synthesizes source and target audio for every family.

- `qwen3-customvoice` accepts `speaker_list`. A speaker is chosen when a family
  is admitted and remains fixed for that family. Appended speakers affect only
  future families. Before generation, every loaded TTS replica checks the
  configured list against its public speaker capability; unsupported speakers
  fail with both the rejected and available ids, and a backend that cannot
  enumerate speakers is rejected for this mode.
- `moss-tts-v1.5` uses source `reference_audio`. Every declared source slot must
  provide source waveform audio. The built-in `covost2` binding does; WMT19
  does not. Reference-audio generation does not run speaker-id validation.

Codec is intentionally absent from generation. Final snapshots publish
waveforms, and the consuming runtime encodes them online.

## Load, status, generation and toy

Every final snapshot is an incremental delta. `load()` validates the final
catalog and reads every snapshot from the first delta through the current latest
delta to assemble the complete dataset. The returned object's length and
snapshot set never change; call `load()` again at an epoch boundary to rebuild
from the first snapshot and include newly published deltas. If no first final
snapshot exists it raises `FileNotFoundError`. Catalog, index, lineage, or
immutable-store corruption also fails directly and never falls back to toy or
generation. `status()` provides a read-only `missing` / published-snapshot
preflight when a caller needs it.

`generate()` is a pure descriptor. It exposes exactly two factory names,
`translation` and `tts`; their dependency order remains workspace-owned code.
The descriptor does not allocate devices for the consuming runtime, require a
fixed card count, publish codec stages, or expose a dependency graph. A
downstream training project may assign one or more devices to either factory;
each process loads one model replica per visible device.
Each factory command executes one bounded step, publishes at most one
incremental snapshot, and exits. A scheduler that intends to advance more
revisions starts the command again explicitly; there is no polling or background
refresh loop in the dataset or producer.

`toy()` builds deterministic waveform pairs without loading translation or TTS
models. It is used only when no first snapshot exists and the run has a single
visible device, so model and online-codec performance are still measured.

The two factories publish structured progress independently. Their logs name
the current revision, exact upstream snapshot, stage elapsed time, completed
rows and published snapshot. Only the final TTS catalog is visible to training.

## Production identity and catalog integrity

The production producer never loads test fake backends. Setting
`S2ST_FAKE_BACKEND` is an error; `FakeTranslator` and `FakeTTS` exist only as
in-process test fixtures.

Provider identity includes the pinned model/checkpoint revisions, runtime and
semantic inference options. Execution placement such as `device` or
`device_map` is excluded, so replicas on different configured devices must
still report one identical backend identity. Dtype and attention/runtime
options that can change generated values remain part of that identity.

The final catalog accepts only its current schema; older layouts do not enter
through a silent compatibility path. Publishing a new TTS delta reads and
hashes the complete new store once. Historical stores are then validated by
their bound filesystem-tree identity without rereading waveform bytes, and
catalog summaries locate an old family's first waveform without scanning
historical pair indexes. Any ordinary mutation, replacement, deletion or mode
change makes `load()` fail validation and never falls back to toy or generation.

## Dataset growth and views

Growth is measured in source families:

```yaml
initial_sources: 8
interval_sources: 256
```

New languages first backfill old families, then bring the new language's own
sources up to date, and finally resume ordinary round-robin vertical growth.
Languages, source slots and speakers may only be appended; existing entries
cannot be removed, renamed or reordered. This ordering and all append-only
snapshot identity rules are implemented by `anydataset.synthesis.s2st`.

A revision with no immediately available work is idle, not complete: it does
not seal the lineage, and `load()` still rebuilds the complete dataset from all
published deltas. Only an explicit sealed state stops further publication.

The entrance accepts pair/source layouts and source-language, target-language,
source-slot, speaker and schema filters. These produce views over the same
published catalog; they do not create a separate lineage.
