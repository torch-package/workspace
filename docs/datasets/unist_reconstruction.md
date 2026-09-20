# UniST BiCodec reconstruction views

UniST stores paired BiCodec codes.  Reconstruction is exposed as two
independent append-only resources so each stage can be produced, resumed, and
read while its upstream is still growing:

```text
UniST BICODEC
  -> UniST.decode_bicodec()
    -> decoded waveform view
    -> waveform.tokenize("glm4")              # discrete reconstructed view
    -> waveform.tokenize("longcat")           # LongCat from reconstructed waveform
    -> waveform.pre_vq(role=Role.SOURCE)       # continuous distillation view
```

The waveform and tokenizer stages have independent `status()`, `produce()`,
`load()`, and `open_live()` operations.  Tokenizer producers should run with
`--follow`; they repeatedly consume the committed waveform backlog and do not
require the waveform stage to be sealed.  A reader that must see new committed
segments should use `open_live()` rather than `load()`.

Example commands:

```bash
python -m scripts.unist.bicodec_reconstruction produce waveform \
  --device cuda:0 --max-new-samples 1024

python -m scripts.unist.bicodec_reconstruction produce glm4 \
  --device cuda:0 --follow

python -m scripts.unist.bicodec_reconstruction produce longcat \
  --device cuda:0 --follow
```

The reconstructed GLM4/LongCat views have separate roots and identities from
any canonical UniST tokenizer views.  They represent
`Tokenizer(BiCodecDecode(BiCodec))`, not the original UniST codec targets.

### 物理根与显式 root 契约

默认根来自逻辑资产声明 `unist/reconstructed`（`parent: static`，
`relative: datasets/unist_reconstructed`），资源模块在它下面追加
`<revision>/bicodec_waveform/<split>`（waveform）和
`<revision>/tokenizer/<tokenizer>/<split>`（GLM4/LongCat）。分片 staging 用
`unist/reconstructed/staging` 声明解析，它是可丢弃的物化中间面，因此声明在 scratch 侧
（`parent: dynamic`）；location 需要把 staging 放到别的挂载时只覆盖该条目，而不是改资源模块。

`root` 参数是 **最终产物目录**，不是由 loader 再追加
`bicodec_waveform/<split>` 的父目录：`decode_bicodec(root=R).output_dir == R`，
`waveform.tokenize("glm4"|"longcat", root=T).output_dir == T`。生产运行时如果要固定到
某个 location 已有的产物树，必须显式传 root；只依赖默认派生出的 tokenizer 根会静默
打开一个空视图。`open_live()` 才是随产物增长读取的正确入口，`load()` 只读已提交的固定
快照。LongCat 这条 lineage 与 `jobs/unist/longcat.sh` 不同：后者在线解码 BiCodec 写入
`unist_tokenized/longcat`，不消费 reconstructed waveform store。

显式 root 优先于 `STATIC_HOME` / `DYNAMIC_HOME` 环境覆盖，再优先于 YAML 默认。

## GLM pre-VQ targets

The formal continuous target is exactly the GLM encoder `hidden_states`
argument immediately before:

```python
vector_quantize(hidden_states, self.codebook.weight)
```

It is not a codebook embedding and is not obtained from a forward hook.  The
AnyTrain GLM feature adapter executes the validated encoder prefix explicitly, quantizes
that same tensor, and by default requires its IDs to be 100% identical to the
official complete GLM forward.  Valid frames are also checked for finite values
and exact nearest-codebook reproduction.

```python
from anydataset.types import Role
from scripts.unist.pre_vq_targets import produce
from zhuyin.datasets.unist import UniST

waveform = UniST(split="train").decode_bicodec()
targets = waveform.pre_vq(role=Role.SOURCE, feature_dtype="float32")
produce(targets, device="cuda:0", max_new_samples=100)

record = targets.open().get(sample_id)
assert record.target_features.shape == (record.target_length, 1280)
assert record.target_ids.shape == (record.target_length,)
```

`role` is explicit and part of manifest identity.  The experiment convention
maps English UniST training to `Role.SOURCE` and Chinese training to
`Role.TARGET`; the resource does not infer language from a physical path.

### Artifact schema

Each artifact root contains one immutable `manifest.json`, an append-only
`index.jsonl`, and immutable multi-utterance `shards/*.pt` files.  Shards
concatenate `target_features`, `target_ids`, `offsets`, and `lengths`; there is
no one-file-per-utterance layout.  An index record contains `sample_id`,
`source_index`, `semantic_length`, `target_length`, `token_length`, shard,
offset, and shard SHA256.  `PreVQTargetStore.get(sample_id)` is the supported
downstream adapter; shard paths and offsets are intentionally not part of the
model contract.

The manifest records:

- UniST dataset, split, role, revision, inherited sample-ID scheme, and exact
  decoded-waveform input identity;
- BiCodec repository/model revision and decoder implementation revision;
- GLM tokenizer weights revision, GLM source Git revision, raw codebook dtype
  and SHA256;
- the exact extraction point, structural adapter implementation, quantize and
  pooling positions, and whether official-forward ID parity was required;
- target definition (`reconstructed`), stored feature dtype/dimension, declared
  repeat tolerance, materializer Git revision/source SHA256/creation time, and
  append-only storage format.

`float32` is the production default.  `float16` and `bfloat16` are accepted only
when official GLM `vector_quantize` of the stored values, on the extraction
device, preserves every extracted ID; otherwise the writer fails before
publishing the shard.  The gate uses that same official function, not a second
local nearest-neighbor GEMM.

### Commands and gates

```bash
# Produce a resumable source-role prefix. The first batch is repeated to prove
# determinism and every extraction checks official-forward token parity.
jobs/unist/reconstruct_pre_vq.sh --split train --max-new-samples 100

# Verify all stored features, IDs, finite values, and the manifest codebook.
python -m scripts.unist.pre_vq_targets verify \
  --split train --role source --device cuda:0

# Record real T%4 evidence. A formula is reported only if all four residues are
# present and exactly one candidate matches every observation.
python -m scripts.unist.pre_vq_targets audit-lengths \
  --split train --role source --output debug/unist-pre-vq-length-audit.json

# Export aligned reconstructed/original GLM IDs and globals for the separately
# owned frozen-downstream oracle. This does not execute or score an oracle.
python -m scripts.unist.pre_vq_targets oracle-inputs \
  --split test --role source --limit 100 \
  --output debug/unist-pre-vq-oracle-inputs.jsonl
```

The length audit records the real `(semantic_len, pre_vq_len, token_len)` for
each `T % 4` residue and separately tests `floor(T/4)`, `(T+2)//4`, and
`ceil(T/4)`.  It never assumes `ceil(T/4)`.  Model/loss downsampling remains
outside this resource and is unchanged by this chain.
