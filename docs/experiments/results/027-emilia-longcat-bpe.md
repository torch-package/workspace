# 027 — Emilia LongCat 16k BPE pipeline (nested fracs)

## Status

Implementation landed in workspace; **full US corpus prepare + 6/12/18 train +
convergence report not yet executed**. This note records the contract so the
first production run can append measured overlap and the chosen frac.

The corpus-planning, compact and probe steps were later retired; only
`jobs/emilia/longcat_bpe_train.sh` remains as the single BPE entrance and it
now requires an explicit caller-produced `--corpus-dir`.

## Decisions (frozen)

- Use current Emilia LongCat committed prefixes (no wait for seal).
- Held-out: Amphion tar granularity, **2 EN + 2 ZH**, seed `20260909`.
- **Pinned test sets first** (`tests.json`), before train-frac sampling:
  - `compress` = **80%** of held-out Emilia tokens
  - `task` = remaining **20%** (disjoint)
  - Each set tops up sealed MOSS so **Emilia:MOSS = 8:2** by tokens
- Nested train fracs: **6% / 12% / 18%** of eligible tokens (zh:en token-balanced).
- No DNSMOS in v1; tar stratification + speaker utterance cap (default 256).
- Final train mix: Emilia **80%** + sealed MOSS LongCat **20%** (token budgets).
- Target vocab: **16k** semantic-only (`codebook_sizes=(8192,)`).
- Gate: adjacent-frac merge overlap **> 99%**; prefer the smaller converged frac.
  Report evaluates on frozen `compress` / `task` only (no random resample).

## Entrypoints

| Step | Command |
|------|---------|
| Corpus (external) | produce `$CORPUS_DIR/{manifest,heldout,tests,frac_XX}.json` |
| Train | `jobs/emilia/longcat_bpe_train.sh train --corpus-dir "$CORPUS_DIR" --frac {6,12,18}` |
| Report | `jobs/emilia/longcat_bpe_train.sh report --corpus-dir "$CORPUS_DIR" --report $DYNAMIC_HOME/debug/emilia-longcat-bpe/convergence.json` |

Outputs:

- Corpus manifests (caller-produced): `$CORPUS_DIR/{manifest,heldout,tests,frac_XX}.json`
- Artifacts: `$STATIC_HOME/bpe/longcat/vocab_16k_minfreq_0_maxlen_none_codes_8192_samples_{6,12,18}/`
  (`Artifact.sample_limit` encodes the frac tag)

## Local verification

The retired corpus/compact/probe tests have been deleted; the training entrance
is verified with `python -m scripts.emilia.longcat_bpe_train --help`.

## Follow-up measurements (fill after US run)

- Held-out tars selected:
- `tests.json` digests (compress / task):
- Eligible frames EN/ZH:
- Frac token budgets (6/12/18):
- Merge overlap 06↔12 / 12↔18:
- Held-out compression ratios (compress + task):
- Recommended frac:
