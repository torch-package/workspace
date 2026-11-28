# Streaming S2TT materialized resource

`zhuyin.datasets.streaming_s2tt.StreamingS2TT` is the workspace-owned
producer/reader boundary for streaming S2TT targets. It does not import the
S2S compiler, force aligner, MT model, or LongCat runtime. Those are injected
as a provider factory and therefore remain in the producer environment rather
than the training process.

The resource owns one append-only AnyDataset materialization:

```python
from zhuyin.datasets.streaming_s2tt import StreamingS2TT

resource = StreamingS2TT(
    source_factory=source_factory,  # top-level, reopenable callable
    source_id="emilia/en/train@<revision>",
)

status = resource.produce(provider_factory, device="cuda:0")
reader = resource.load()              # committed prefix only
live_reader = resource.open_live()    # follows future published fragments
handle = resource.start(provider_factory, device="cuda:0")
status = handle.wait(timeout=None)
```

`source_factory()` must return a `MapStyleABC` with stable `sample_id()`
values and `(Role.SOURCE, Modality.TEXT)` containing the complete source
request. The source sample may also contain full audio and codec views for the
provider; the binding keeps only source text in the target store. The provider
returns `(Role.TARGET, Modality.TEXT)` whose text is the serialized
`S2TT_STREAMING` target record. The target item must expose `TextView.TEXT` as
its `output` attribute and a `TextMeta.LANG` value.

`produce()` is resumable and commits only complete source-indexed fragments.
`start()` calls the same materializer in an independent process. A reader sees
only the atomically published prefix; `open_live()` waits for later commits and
does not expose staging fragments. The output root defaults to the
`s2tt/streaming` asset declaration in `src/zhuyin/_locations/assets.yaml` plus
`<source_id>/<split>`, and the writer staging root defaults to the
`s2tt/streaming/staging` entry. The published root is a permanent asset while
staging is a disposable scratch face, so the staging entry declares
`parent: dynamic`; a location with a different layout overrides those entries in
its own YAML instead of changing this module. Explicit `root` / `staging_root`
arguments keep priority over the environment and the YAML defaults.

`identity_ignore_keys` lists the materialized identity fields a read-only consumer
tolerates drifting; anydataset restricts the supported keys. A live input store
grows between catalog seals, so a reader of its committed prefix passes
`frozenset({"input_id"})`. The default empty set keeps the identity check strict.

For a batch producer, implement `call_batch(samples)` on the provider and pass
`ViewMaterializationOptions(batch_size=N, fragment_samples=M)` to `produce()` or
`start()`. The materializer validates one output per input, publishes complete
fragments only, and a reader opened with `open_live()` can observe each committed
prefix while production is still running. The S2TT resource test covers a
two-sample batch and reads the first prefix before waiting for the final seal.

The S2S repository supplies the provider implementation and pure
`aligned_units → clauses → episodes` compiler. It should not create its own
queue, checkpoint cursor, or target-store reader.

## Entrance performance baseline

Run `jobs/streaming_s2tt/materialization_performance.sh` to benchmark the
entrance with a deterministic fixture provider. The report records synchronous
and background-process wall time, samples/s, committed fragment watermark
transitions, and `load()`/`open_live()` latency under
`$DYNAMIC_HOME/debug/s2tt-streaming-materialization/<run>/report.json`.
This baseline intentionally excludes force-aligner and MT model time; replacing
the provider is the next performance measurement once those runtimes are wired.
The wrapper sets `umask 0000` because AnyDataset `WritePermissions` is
umask-respecting: without it, segment metadata stays `0600` under a restrictive
child-process umask and the development user cannot read the committed store.
