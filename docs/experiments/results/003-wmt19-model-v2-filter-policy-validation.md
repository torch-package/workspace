# WMT19 `model_v2` Filter Policy Validation

## Outcome

The final `model_v2` policy passed the 100,000-row validation and is suitable
for a gated full-train materialization. The code is at workspace revision
`9b8a7d2`; the final generation is `748c14bc5afa483ebe7ebcdab2a05f68`.
This revision includes the conservative cross-lingual numeric-equivalence
follow-up described below.

The public default filter, `model_v1`, and their existing generations were not
changed. `model_v2` remains an explicit raw-WMT19 filter and the public loader
still selects only its `accept` partition.

## Final 100k distribution

| Label | Count | Share |
| --- | ---: | ---: |
| `accept` | 94,414 | 94.414% |
| `review` | 5,560 | 5.560% |
| `reject` | 26 | 0.026% |

The most frequent final review findings were:

| Finding | Total flags | Review flags | Interpretation |
| --- | ---: | ---: | --- |
| `number_value_mismatch` | 2,955 | 2,945 | Remaining conservative bucket after strict numeric equivalence. |
| `bicleaner_score_review` | 1,588 | 1,588 | Below the accepted score boundary. |
| `source_replacement_chars` | 843 | 843 | Corrupted source text containing `U+FFFD`. |
| `identical_text` | 232 | 232 | Mostly short numeric/table values identical on both sides. |
| `bicleaner_score_threshold_margin` | 128 | 128 | Deterministic margin around a score boundary. |
| `source_script_low` | 131 | 131 | Low-script-content source. |
| `target_long` | 97 | 97 | Moderate, recoverable length-ratio anomaly. |
| `source_control_chars` | 36 | 36 | Mostly aligned text with zero-width controls. |
| `target_replacement_chars` | 12 | 12 | Corrupted target text containing `U+FFFD`. |

All 26 rejects had `target_extremely_long`; 10 also had a number mismatch. Hard
rows are not sent through Bicleaner, so their score is intentionally missing.

## Policy evolution on the same input

| Revision | Accept | Review | Reject | Main policy |
| --- | ---: | ---: | ---: | --- |
| `c70794a` | 86,459 | 13,478 | 63 | `accept >= 0.6`; control characters hard-rejected. |
| `b14e143` | 91,567 | 8,407 | 26 | `accept >= 0.45`; threshold margins and controls reviewed; hyphenated-year fix. |
| `cd3a16d` | 90,856 | 9,118 | 26 | Unicode replacement characters reviewed. |
| `2637286` | 90,626 | 9,348 | 26 | Exact source/target text reviewed, including short table values. |
| `9b8a7d2` | 94,414 | 5,560 | 26 | Conservative numeric values normalized across languages and formats. |

The final accept partition contains 4,705 rows with scores in `0.451-0.60`:
1,660 in `0.451-0.50`, 1,322 in `0.50-0.55`, and 1,723 in `0.55-0.60`.
Relative to the original `0.6` policy, final accept grew by 7,955 rows while
replacement characters, exact text, and unresolved number mismatches still
remain outside automatic accept.

This is a better interpretation than treating the threshold ratio as the
recovery: deterministic soft findings can still keep a high-scoring or newly
eligible row in review.

## Human sample review

The pre-numeric `2637286` deterministic reservoir contains 32 accepts, all 26
rejects, and 32 reviews. Judgments below are small qualitative checks, not
population estimates; the numeric follow-up audit is reported separately.

- `accept`: 31/32 were broadly aligned. One row (`81060`) had an extra English
  sentence absent from the Chinese side. Four aligned rows had visible source
  typo or quote-format issues, showing that bilingual adequacy is not a full
  text-cleanliness guarantee.
- `reject`: 26/26 were valid severe truncation/segmentation rejects: a closing
  quote or city dateline was paired with a much longer English segment.
- `review`: 29/32 were broadly aligned and three (`42550`, `74174`, `74201`)
  were clear semantic/segment mismatches. Among the aligned rows, five had
  `U+FFFD` corruption and one had heavily garbled Chinese; these are correctly
  excluded from automatic accept by the new review policy.

An independent pre-numeric accept audit sampled 12 rows per newly admitted score
band. Of 36 rows, 34 were broadly aligned and two had a material lexical or
phrase-level translation problem. Six of the otherwise aligned rows had
visible one-character typos or malformed wording. No sharp quality cliff was
observed at `0.50` or `0.55`, so the sample does not justify moving the score
boundary upward again; model score alone also cannot repair source-side typos.

### Concrete findings

The accept reservoir confirms that the partition is useful but not perfectly
clean:

- raw `81060` is a genuine partial false accept. Chinese ends after saying that
  the solution need not choose between prohibition and legalization, while
  English adds `The worst prohibition is the prohibition to think.`
- raw `10378` is aligned but contains `伤害最多的使它们自己`, apparently a
  one-character `使/是` source typo.
- raw `57385` is aligned but begins with an unmatched opening quote. These
  surface defects are not recoverable by moving only the bilingual threshold.

The review reservoir separates three useful sub-populations:

- Correct semantic catches: raw `42550` pairs a short generic Chinese claim
  about banks with two unrelated English sentences about US and Swiss central
  banks; `74174` and `74201` are similarly mismatched segments.
- Correct corruption catches: raw `26809`, `30807`, `32622`, `66931`, and
  `83771` are semantically aligned but contain `U+FFFD` in Chinese. They should
  not enter TTS training unchanged.
- Conservative numeric false alarms: `31592` has `6.8亿` versus `680 million`,
  `39828` has `16亿` versus `1.6 billion`, `52226` has `2.7亿` versus
  `270 million`, `64314` has `1 000亿美元` versus `$100 billion`, and `84682`
  expresses `3/4` and `1/4` as English words. These are aligned and motivate a
  later numeric-equivalence layer, but not an unreviewed relaxation.

The reject reservoir is much cleaner than review. Raw `970` has only a closing
quote on the Chinese side against a long English paragraph; raw `20534` has
only the `布宜诺斯艾利斯` dateline against a full two-sentence English
paragraph. All 26 rejects have the same severe truncation shape.

The newly accepted score bands also show why score-only cleanup has limited
returns. Raw `21785`, `57448`, and `97060` are aligned but contain obvious
Chinese typos; raw `69450` mistranslates `accountability`, and raw `64675` has
a material phrase-level wording divergence. These errors occur across multiple
score bands rather than forming a clean cutoff.

## Numeric-equivalence follow-up

The final numeric layer keeps an exact `Counter` of normalized values; it does
not discard extra values or reduce multiplicity to a set. It recognizes:

- Unicode full-width numeric forms while suppressing NFKC fraction expansion;
- numeric atoms across `—`, `–`, `~`, `至`, and hyphenated ranges;
- Chinese `万`, `亿`, `万亿`, and audited `万多亿` against English
  `thousand`, `million`, `billion`, and `trillion`;
- numeric Chinese century/decade expressions such as `20世纪90年代 ↔ 1990s`;
- Chinese numeric months against an explicit matching English month name.

Relative to revision `2637286`, 3,873 old `number_value_mismatch` rows no
longer have that finding: 3,801 moved from review to accept, 71 remain review
for another finding, and one remains a hard reject. Thirteen old accepts newly
move to review. Eleven are clear value/magnitude errors that the old surface
parser missed, for example `500多万 ↔ 500 million`, `1.5亿美元 ↔ $1.5
trillion`, and `700亿美元 ↔ $700 billion`. The other two use `兆` for
`trillion`; `兆` is intentionally not normalized because the same character
also appears in `兆瓦` and its scale is context-dependent.

The recovered shapes overlap and therefore do not sum to 3,873: 1,577 mention
cross-language months, 1,377 scaled units, 528 ranges, 515 century/decade
forms, one full-width digit case, and 86 other normalized forms such as Chinese
comma grouping.

A deterministic 52-row audit includes six samples from each recovered shape,
eight recovered rows that remain review/reject, and all 13 newly introduced
numeric reviews. The recovered accept samples were aligned across all audited
shapes. Rows with a separate corruption or low Bicleaner finding remained in
review; the known semantic mismatch at raw `39907` remains review. All 11 clear
new magnitude catches are valid reviews, while the two `兆` rows are aligned
but correctly stay conservative. Complex written fractions, temperature
conversion, inferred shared range units, and general Chinese/English number
words remain out of scope.

## Performance and observability

The clean pre-numeric 100k RTX 4090 baseline used the same model path and
execution settings, before the constant-time exact-string and numeric checks
were added:

| Metric | Value |
| --- | ---: |
| End-to-end filter time | 224.8 s |
| End-to-end rate | 444.8 sample/s |
| Baseline structured scan rate | 446.6 sample/s |
| Predicate worker rate | 454.5 sample/s |
| Predicate calls | 196 |
| Mean effective batch | 510.2 |
| Predicate time | 210.9 s |
| Loader wait | 8.19 s |
| Writer backpressure | 0 s |
| OOM count | 0 |
| Split/call ratio | 0 |
| Peak task VRAM | 5,014 MB |
| Resident-window mean SM utilization | 58.2% |
| Resident non-zero duty fraction | 68.7% |
| Conditional-active mean SM utilization | 84.7% |
| Maximum sampled SM utilization | 98% |

The resident window includes telemetry rows with more than 1 GB allocated.
Conditional-active utilization averages only non-zero SM samples within that
window; the difference from the resident mean measures between-batch duty gaps,
not a weak active kernel.

The final `2637286` 100k run completed in 226.4 seconds at 441.8 sample/s, with
196 predicate calls, zero OOMs, zero split/call ratio, and zero writer
backpressure. Its aggregate GPU memory telemetry was contaminated by a short
external process that raised the sampled device peak to 20.9 GB, so GPU means
from that run are not used. A separate clean final-code 16,384-row window
reconfirmed a 5,014 MB task peak and 98% sampled active utilization.

The new anydataset summaries were sufficient to separate model time, loader
wait, output-queue blocking, writer backpressure, effective batch sizes, OOM
splits, and scan/writer rates. Workspace-side telemetry remains necessary for
GPU utilization, memory, and power.

The final numeric revision completed the same clean 100k workload in 239.2
seconds at 418.0 sample/s. Its worker processed 427.95 sample/s with 196 calls,
a 510.2 mean effective batch, 225.75 predicate seconds, 7.05 loader-wait
seconds, zero writer backpressure, zero OOMs, and a zero split/call ratio. Peak
task memory remained 5,014 MB. In the resident GPU window, mean SM utilization
was 50.0%, non-zero duty was 59.7%, conditional-active utilization was 83.7%,
and sampled maximum utilization was 98%.

The 14.4-second end-to-end difference from the 224.8-second clean baseline is
not the cost of numeric normalization alone. A same-process CPU A/B over the
same 100k samples measured 35.2 seconds for deterministic state construction
with the numeric pair disabled and 37.6 seconds with it enabled, about 2.4
seconds incremental. Conditional-active GPU utilization and resident power
were nearly unchanged (`84.7% → 83.7%`, `209.7 W → 209.3 W`), while non-zero
duty fell (`68.7% → 59.7%`). The remaining wall-time difference is therefore
an inter-batch duty / run-window effect rather than weak active kernels or a
large Python normalization regression. The first unoptimized numeric attempt
was slower still at 249.0 seconds; gating special regex passes reduced the
final runtime by 9.7 seconds.

## Failed-run evidence

Two failed or contaminated attempts were retained because they establish
operational gates:

1. A 100k run on GPU2 was joined by another process after launch. It completed
   inference but had contaminated throughput and could not publish because the
   host `/tmp` filesystem reached zero free bytes during metrics replay.
2. Moving filter output to the workspace dynamic debug store avoided the full
   local filesystem. The anydataset source cache still required its own logical
   source entry; a read-only symlink to the already validated local WMT shard
   restored the offline load contract.

Production should therefore write filter generations and reports to a
capacity-checked stable store, treat local `/tmp` only as a read-only runtime /
model/source optimization, and verify same-GPU process isolation before using
telemetry as evidence.

## Decision

- Keep `batch_size=512`, `num_workers=0`, and OOM binary-split fallback for a
  clean 24 GB card.
- Keep the nominal `0.45` accept boundary and `±0.001` review margin.
- Accept only exact numeric-value multisets covered by the audited equivalence
  layer; keep `兆`, written fractions, number words, conversions, inferred
  units, and all remaining mismatches in review.
- Route control characters, Unicode replacement characters, and exact
  source/target text to review.
- Do not interpret `accept` as typo-free text; it means no deterministic policy
  finding plus sufficient bilingual score.
- Gate full-train materialization on a stable model-v2 runtime and destination
  free-space check.
