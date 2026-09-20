# UniST pre-VQ arms and data-entry audit

## Scope

US MLP A100 smoke comparison for the six pre-VQ distillation arms, followed by
a read-only data-entry audit using `open_live()` and committed pre-VQ indexes.

## A–F smoke runs

All six pods completed successfully with 200k training tokens, 100 train
samples, 50 validation samples, and validation every 50k tokens.  These runs
validate construction, data loading, validation, and checkpoint writing; they
are not long-run architecture rankings.

| Arm | Configuration | MLP job |
| --- | --- | --- |
| A | conv, `d_model=256`, linear head, mean global | 68114 |
| B | conv, `d_model=256`, MLP head, mean global | 68115 |
| C | patch-merge, `d_model=256`, MLP head, stages 2/2/2, mean global | 68117 |
| D | patch-merge, `d_model=256`, MLP head, stages 2/3/6, mean global | 68118 |
| E | patch-merge, `d_model=512`, MLP head, stages 2/3/6, mean global | 68119 |
| F | patch-merge, `d_model=512`, MLP head, stages 2/3/6, unit-aware global | 68120 |

The next meaningful comparison is D/E/F under the same longer token budget.

The oracle gate is already completed in the existing project experiment record;
it is not being rerun here.  The remaining work is extraction and geometry, not
re-establishing the oracle upper bound.

## Data-entry audit

The MLP probe initially reported zero live waveform samples because it passed
an invented nested path (`.../unist_reconstructed/<revision>/bicodec_waveform/train`).
The production jobs use `/zoomai/video/yin.zhu/datasets/unist_reconstructed`
as the final waveform root.  With the corrected roots, MLP job 68165 completed
successfully.

The source view is readable and has stable IDs such as
`spec:6c49530917473632:0`.  The first samples expose BiCodec semantic
`[T,1]`, global `[32,1]`, and GLM4 `[ceil(T/4),1]`-scale views.  The probe also
verified that committed pre-VQ rows are contiguous, sample IDs match the
source prefix, and `pre_vq_length == token_length`.

The root contract is now documented above and the probe requires separate
`--waveform-root` and `--glm4-root` arguments, preventing accidental fallback
to an unrelated empty tokenizer directory.

## Follow-up execution

MLP job `68181` is the continuous source-role pre-VQ producer.  It follows the
committed waveform prefix from 67686 and appends to:

```text
/zoomai/video/yin.zhu/datasets/unist_reconstructed/
  9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f/pre_vq/reconstructed-v2/source/train
```

Once this prefix is readable, the next experiment is an `open_live` geometry
audit.  The D/E/F long runs are deliberately deferred until that audit and a
larger continuous feature prefix are complete.

Job 68173 was stopped by the append-only manifest guard because the existing
legacy pre-VQ root had a different materializer identity.  It was not
overwritten; 68181 uses the versioned `reconstructed-v2` root instead.
