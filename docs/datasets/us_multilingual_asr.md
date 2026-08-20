# US multilingual ASR manifests

`zhuyin.datasets.us_multilingual_asr.USMultilingualASR` is a US-only,
fixed-path reader for three existing Lhotse/Icefall-style gzip JSONL manifests.
It does not download or rewrite source data.

```python
from zhuyin.datasets.us_multilingual_asr import USMultilingualASR

dataset = USMultilingualASR(manifest="cmn").load()
sample = next(iter(dataset))
```

Available manifest names are `cmn`, `en_800k`, and `en_280k`. Each row is
converted to an `AudioView.FILE` plus `TextView.TEXT`; `recording.sources` and
`supervisions[].text` are read lazily from the gzip stream.

## US mount contract

The entrance is valid only when `LOCATION=us` (or US marker detection) resolves
the workspace location. The US node must already provide these mounts:

| Local path | Observed source | Used by |
| --- | --- | --- |
| `/share5` | `datastore.eng-zoom.local:/export/audio_team` via NFS | Chinese manifest |
| `/zoomai` | US pre-mounted Ceph filesystem | English manifests and referenced audio for all three |

The loader does not mount either filesystem. If a mount is absent, it raises a
clear `FileNotFoundError`; mount setup belongs to the US host/task submission.
