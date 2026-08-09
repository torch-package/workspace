# Synthetic S2ST

`zhuyin.datasets.s2st` is the workspace entrance for an append-only synthetic
speech-to-speech translation dataset. Its lineage pins the dataset
name, complete translator/TTS profiles, voice mode and speaker seed; ordered
languages, source slots and the current speaker pool advance through
append-only declaration revisions. The lineage is not tied to WMT19 or any
other physical dataset. WMT19 is only one possible monolingual text source.

```python
from zhuyin.datasets.s2st import FactorySpec, source

resource = source(
    languages={
        "zh": [{"name": "wmt19-zh", "dataset": "wmt19.zh"}],
        "en": [{"name": "wmt19-en", "dataset": "wmt19.en"}],
    },
    translator="qwen3-0.6b",
    tts="qwen3-customvoice",
    speaker_list=["vivian", "ryan"],
    initial_sources=8,
    interval_sources=256,
)

tts_status = resource.status()
tts_dataset = resource.load()
source_dataset = resource.load(stage="source")
translation_dataset = resource.load(stage="translation")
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

Each logical stage owns an independently published catalog:

```text
source@r -> translation@r -> tts@r

root/catalogs/source.json
root/catalogs/translation.json
root/catalog.json              # tts, kept as the default consumer path
```

`load(stage=...)` validates the selected catalog and reads every incremental
snapshot from its first delta through the committed watermark visible when the
reader is constructed. The returned map-style dataset does not poll or run a
background refresh task. Its length and index set stay fixed for its entire
lifetime; call `load()` again at an explicit workflow boundary to see later
publications. A stage with no published snapshot is a valid empty, unsealed
prefix. The default stage is `tts`, so ordinary training continues to use
`resource.load()` without naming a stage.
Producer workflows and diagnostics can read an upstream stage immediately after
it publishes:

```python
resource.load(stage="source")
resource.load(stage="translation")
resource.load(stage="tts")
```

`status(stage=...)` follows the same stage selection and also defaults to `tts`.
Another stage being available does not change the selected stage's prefix.
Catalog, index, lineage, or immutable-store corruption fails directly and
never falls back to toy or generation.

The catalog plus its immutable snapshot stores is already the complete logical
dataset format. S2ST does not require a compact or merge pass; a downstream that
specifically requires one physical store can run an explicit generic anydataset
materialization workflow.

`generate()` is a pure descriptor. It exposes three independently runnable
factory names: `decisions`, `translation` and `tts`; their dependency order
remains workspace-owned code.
Each factory accepts its own `FactorySpec`, so device groups and inference
options are independent:

```python
generation = resource.generate(
    decisions=FactorySpec(
        options={"batch_size": 1024},
        num_workers=2,
    ),
    translation=FactorySpec(
        devices=("0",),
        options={"batch_size": 16},
        num_workers=2,
    ),
    tts=FactorySpec(
        devices=("1", "2", "3"),
        options={"max_new_tokens": 96, "temperature": 0.7},
        num_workers=2,
    ),
)
```

The device ids are copied to `CUDA_VISIBLE_DEVICES` for model factories;
`decisions` may omit devices because it does not load a model. The producer
spawns one independent process per visible model device; each process loads
exactly one model replica and receives its own upstream row partition.
Translation currently accepts only `batch_size`; TTS accepts
`max_new_tokens`, `temperature`, `top_p`, `seed` and JSON-serializable `extra`;
decision options are the anydataset filter execution options. Unsupported
options fail before model loading.

`num_workers` controls physical-store I/O and is independent for all three
factories. Each model process uses that many DataLoader workers to read its
immutable upstream snapshot partition; the decision factory forwards the same
setting to its bounded filter materialization. After model processes finish and
release their models, final snapshot assembly uses one owning process to decode
and write staged one-row stores. Waveform tensors therefore do not cross a
multiprocessing queue, and NAS-backed stores do not depend on temporary
parallel-part cleanup. Placement and worker counts are execution settings and
do not enter provider or snapshot identity.

The descriptor does not publish codec stages or expose a dependency graph.
Each factory command executes one bounded step, publishes at most one
incremental snapshot, and exits. A scheduler that intends to advance more
revisions starts the command again explicitly; there is no polling or background
producer loop. Consumers reopen the selected stage at an explicit planning
boundary to observe a newer committed watermark.

Every producer invocation appends one JSONL record to
`<root>/profiles/{translation,tts}.jsonl`. Records include physical and
process-local device ids, factory options, `num_workers`, model-load and stage
durations, action and snapshot counts, pairs per second, peak allocated bytes
per physical device, and failure details. The `workers` entries report load
time, stage time, sample count and peak memory for each device process. Use
these records to tune decision I/O and choose the translation/TTS device ratio;
do not infer that ratio from model parameter counts alone.

`toy()` builds deterministic waveform pairs without loading translation or TTS
models. It is an explicit bounded performance fixture; it is never an implicit
fallback for a missing or corrupt published stage.

The three factories publish structured progress independently. Decision logs
report expected, completed and pending decision samples. Translation and TTS
logs name the current revision, exact upstream snapshot, stage elapsed time,
completed rows and published snapshot. Decision production publishes its
committed prefix before translation starts; translation publishes its own
catalog before TTS, and each stage can be loaded independently. Training reads
TTS by default.

## Production identity and catalog integrity

The production producer never loads test fake backends. Setting
`S2ST_FAKE_BACKEND` is an error; `FakeTranslator` and `FakeTTS` exist only as
in-process test fixtures.

Provider identity includes the pinned model/checkpoint revisions, runtime and
semantic inference options. Execution placement such as `device` or
`device_map` is excluded, so replicas on different configured devices must
still report one identical backend identity. Dtype and attention/runtime
options that can change generated values remain part of that identity.

Each stage catalog accepts only its current schema; older layouts do not enter
through a silent compatibility path. Publishing a new delta reads and hashes
the complete new store once. Historical stores are then validated by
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
snapshot identity rules are owned by the workspace S2ST resource. AnyDataset
only supplies canonical datasets, stores, filters and snapshot composition.

A revision with no immediately available work is idle, not complete: it does
not seal the lineage, and `load()` still rebuilds the complete dataset from all
published deltas. Only an explicit sealed state stops further publication.

The entrance accepts pair/source layouts and source-language, target-language,
source-slot, speaker and schema filters. These produce views over the same
published catalog; they do not create a separate lineage.
