# WMT19 `model_v1` Filter Sample Audit

## Scope

This audit examines actual samples from the completed native WMT19 zh-en
`model_v1` generation `817bfaa8685f4648947bec68df2e1e6e`. The production run
classified the 19,820,495 lightweight-filter `accept` pairs as:

| Label | Count | Share |
| --- | ---: | ---: |
| `accept` | 10,557,528 | 53.27% |
| `reject` | 3,259,393 | 16.44% |
| `review` | 6,003,574 | 30.29% |

The production run disabled per-sample metrics, so this audit re-ran the same
pinned predicates on deterministic samples. It did not mutate the published
cache.

## Method

- Quantitative sample: 256 uniformly sampled rows per label, seed `20260805`.
- Blind qualitative sample: an independent 24 rows per label, seed `20260806`.
- Re-run batch size: 128 on one RTX 3090.
- Chinese rule: `shibing624/mengzi-t5-base-chinese-correction`, revision
  `e770b823df9e3ca89759f45685e5ed248236dcfb`, edit-ratio threshold `0.05`.
- English rule: `textattack/roberta-base-CoLA`, revision
  `3ccf3a400f2fa75ff257eac171047603ffbe84f1`, acceptability threshold `0.7`.

The human judgments below use "usable" to mean that the pair appears aligned
and useful for translation/TTS data. A title, entity, list item, or legal clause
can therefore be usable even when it is not a standalone English sentence.

## Reproducibility and score distribution

All 768 quantitative samples reproduced their cached label exactly.

| Cached label | Re-run rule labels | GEC edit ratio p50 / p95 | CoLA score p05 / p50 / p95 |
| --- | --- | ---: | ---: |
| `accept` | 256 GEC accept + CoLA accept | 0.000 / 0.0456 | 0.7628 / 0.9511 / 0.9793 |
| `reject` | 153 GEC accept + CoLA reject; 103 both reject | 0.0397 / 0.2772 | 0.0950 / 0.5391 / 0.6870 |
| `review` | 256 GEC reject + CoLA accept | 0.0909 / 0.4298 | 0.7659 / 0.9429 / 0.9782 |

Consequences:

- `review` has one exact meaning: Chinese GEC rejected while English CoLA
  accepted. It is not a generic borderline bucket.
- Every `reject` sample failed CoLA. In this sample, 59.8% passed GEC and
  40.2% failed both rules.
- `accept` and `review` have nearly identical high CoLA distributions. Their
  separation is almost entirely the GEC edit-ratio threshold.
- None of the 768 source or target texts exceeded the 256-token model limits.
  Truncation is not a visible explanation for these labels in typical samples.

## Blind sample assessment

The independent 24-row-per-label inspection produced:

| Label | Clearly usable/aligned | Clear quality problem | Borderline | Main observation |
| --- | ---: | ---: | ---: | --- |
| `accept` | 23 | 1 | 0 | Usually fluent and aligned, but monolingual rules miss semantic mismatch. |
| `reject` | 12 | 7 | 5 | About half of the sample consists of usable headings, entities, lists, or UN/legal clauses rejected by CoLA. |
| `review` | 20 | 3 | 1 | Most are usable pairs rejected because the generative GEC model rewrote punctuation, numbering, names, or short text. |

These are small human-audit counts, not population estimates. They are strong
enough to expose systematic failure modes but not to set a new threshold by
themselves.

## `accept`: high fluency is not translation adequacy

Most inspected `accept` pairs are strong official, legal, scientific, or
general-domain translations. The label is stable and has high English
acceptability scores. It nevertheless does not guarantee pair alignment.

Raw index `24993735` is a clear semantic false acceptance:

~~~text
zh: 你会发现你的同事们会很热情地帮助你.
en: The men made a seat for him, and took him in warmly.
~~~

Both sides are individually fluent, so Chinese GEC and English CoLA accept the
pair even though they do not translate each other. Raw index `21615441` also
passes at a CoLA score of `0.700075` despite corrupted English typography:

~~~text
zh: 褐飞 虱 是一种重要的农业害虫,其对许多杀虫剂都产生了抗药性.
en: Nilaparvata lugens  St ? l is an important agricultural insect pest ...
~~~

The existing lightweight translation checks remove obvious cross-language
artifacts but are not a semantic quality-estimation model. `accept` should be
described as a monolingual-form pass, not a verified translation-quality pass.

## `reject`: CoLA is rejecting domain and segment shape

The reject partition contains genuinely broken English, for example raw index
`19299235`:

~~~text
zh: at work 在工作，忙于他现在正忙着工作，你见不到他的
en: The clock doesn You can not see him since he is at work right now
CoLA: 0.146575
~~~

It also contains many aligned, useful samples that are not ordinary standalone
sentences. Examples include:

- raw `1388166`, `Construction of transport workshop in Kolog`, CoLA
  `0.637934`;
- raw `2681428`, `III. Topics dealt with by the Committee`, CoLA `0.617743`;
- raw `22150365`, an aligned UN resolution clause beginning `Expressing its
  appreciation ...`, CoLA `0.435241`;
- raw `11725242`, a complete aligned military-observation sentence, CoLA
  `0.608710`;
- raw `7444445`, an aligned General Assembly `Decides to include ...` clause,
  CoLA `0.573589`.

CoLA was trained as an English acceptability classifier, not as WMT/UN segment
quality estimation. It treats headings, named entities, lists, resolution
formulae, sentence fragments, and translationese as unacceptable even when the
pair is aligned and useful. Lowering `0.7` slightly cannot solve the domain
problem: usable examples occur well below `0.5`, alongside genuinely broken
English.

## `review`: mostly GEC model behavior, not source quality

The review sample is dominated by false alarms from using generated correction
edit distance as a hard source-quality test.

Formatting-only or low-value rewrites cross the 5% threshold easily:

- raw `15221396`: `决策应以证据为基础，而非臆测。` is changed only to ASCII
  punctuation, edit ratio `0.066667`;
- raw `13905272`: a fluent long sentence is changed only in punctuation, edit
  ratio `0.057692`;
- raw `19253019`: quote/comma formatting produces edit ratio `0.083333`.

Short strings are especially unstable because one edit is a large ratio:

- raw `4851117`: `表9.12` becomes `表十九12`, ratio `0.4`;
- raw `10030650` from the quantitative sample: `附件` becomes `复盖`, ratio
  `1.0`;
- raw `4704011`: `产出` becomes `产出比产出`, ratio `1.5`.

Names, identifiers, and mixed-script spans are frequently corrupted:

- raw `7456276`: `Karni` becomes `Kapni`;
- raw `8792612`: `Yildirim` becomes `Yilderim`;
- raw `1694296`: a paragraph number is rewritten and the beginning of a valid
  UN sentence is corrupted;
- raw `4845086`: `46. Afifi女士` is changed into unrelated text.

The generator can also fail catastrophically on spaced or document-formatted
Chinese. Raw `22419368` has edit ratio `3.025316` because the correction model
repeats and hallucinates phrases, while the original Chinese and English are a
usable aligned UN pair.

Review still contains some real problems. Raw `23188297` pairs `别看他了。`
with `I'll see you across.`, and raw `22618864` pairs `嗯，我明白了。` with
`That would be an obvious conclusion.` The GEC rule places them in review, but
it does so for the wrong reason; only a bilingual adequacy check explains the
actual defect.

## Lightweight prefilter audit

`model_v1` does not run on raw WMT19. It first keeps only the lightweight
filter's `accept` partition, so the 6,164,079 lightweight rejects never receive
GEC, CoLA, or bilingual-model review.

A separate 1,024-row deterministic sample of that reject partition found:

| Lightweight finding | Sample count | Share |
| --- | ---: | ---: |
| `complex_numbers` | 711 | 69.4% |
| `number_value_mismatch` | 280 | 27.3% |
| `placeholder_mismatch` | 40 | 3.9% |
| `identical_text` | 18 | 1.8% |
| `target_long` or `target_extremely_long` | 17 | 1.7% |

Flags can overlap. More importantly, 679 rows were rejected only for
`complex_numbers`, and 268 only for `number_value_mismatch`: 92.5% of the
sample belonged to one of those two single-flag buckets.

Many `complex_numbers` rows are correctly aligned dates, resolution numbers,
paragraph identifiers, and document references. Examples include:

- raw `12687476`: both sides state that the Security Council was enlarged in
  1965 when the United Nations had 117 members;
- raw `5267373`: both sides preserve `25 October 2002`, `S/2002/1211`, paragraph
  6, and resolution 1373 (2001);
- raw `2721728`: both sides preserve section 2.2 and the 1867 constitution;
- raw `10549313`: both sides preserve 22 June 2004.

The `complex_numbers` detector intentionally marks dates, years, decades,
centuries, and several grouped-number forms as ambiguous. Treating ambiguity
as a hard reject is too aggressive for WMT/UN text. The same issue appears in
`number_value_mismatch`: document numbering, Roman numerals, footnotes, and
surface formatting can trigger the rule even when the translated content is
usable.

The placeholder rule also confuses natural-language currency with localization
slots. Raw `22018768` contains `$ 66 600` versus `$66,600`; the target-side
`$66` is parsed as a `$1`-style placeholder while the spaced source form is not.
For natural WMT text, `$` followed by digits should not be a universal hard
placeholder contract.

This means the model policy cannot be repaired only after the lightweight
cache. A high-recall revision must either start from raw WMT19 or preserve the
lightweight ambiguous-number/format partitions as recoverable `review` input.

## GEC normalization ablation

The same 256 `accept` and 256 `review` source samples were re-scored after NFKC
normalization while ignoring whitespace and punctuation. The table reports how
many rows would pass alternative edit policies:

| Policy | `accept` pass | `review` pass |
| --- | ---: | ---: |
| Alphanumeric edit ratio `<= 0.05` | 255/256 | 160/256 |
| Same ratio, or at most one edit | 255/256 | 187/256 |
| Alphanumeric ratio `<= 0.08`, or at most two edits | 256/256 | 223/256 |
| Han-only ratio `<= 0.05`, or at most one edit | 255/256 | 193/256 |

In addition, 114/256 review rows had identical alphanumeric content after
normalization, so 44.5% of the sample differed only in punctuation, spacing,
compatibility forms, or symbols. Ignoring punctuation alone brought 62.5% of
review rows back under the existing 5% threshold. Adding a one-edit allowance
raised that to 73.0% without rejecting an additional sampled accept row.

This is evidence for a low-cost correction, not a complete GEC solution.
Generative corruption of names, numbers, and long spaced text remains, and two
sampled review generations had a gross corrected/source length mismatch. GEC
should remain an audit or review signal rather than the primary hard gate.

## Conclusions

1. The present labels are reproducible, but reproducibility does not imply that
   the policy matches WMT translation usability.
2. `accept` is a useful high-fluency subset but still contains semantic
   mismatches because neither model evaluates bilingual adequacy.
3. `reject` mixes genuinely broken English with a large domain/segment-shape
   false-rejection population. CoLA should not be a universal hard rejection
   rule for WMT segments.
4. `review` is largely a GEC-model-disagreement partition. Discarding all
   6,003,574 review rows through the public accept-only loader is likely an
   unnecessarily large recall loss.
5. The lightweight filter makes ambiguous complex-number and number-format
   findings irreversible before any model stage; this is likely a larger recall
   problem than the later GEC/CoLA thresholds.
6. The 256-token limits did not affect any sampled row; the dominant issues are
   model suitability, threshold semantics, formatting, and named entities.

## Recommended `model_v2` direction

- Keep the existing `model_v1` generation immutable for reproducibility.
- Build the next policy from raw WMT19 or a new high-recall lightweight
  partition. Route complex numbers, ambiguous numeric formatting, natural-text
  `$` forms, moderate length ratios, and short identical strings to `review`
  rather than making them irreversible rejects.
- Do not silently change the public loader to include `review`; expose or test
  an explicit `accept + review` candidate revision first.
- Normalize Unicode/ASCII punctuation and document spacing before measuring GEC
  edit distance. Use a length-aware minimum edit count so one punctuation edit
  cannot reject a short string.
- Protect numbers, Latin identifiers, and named-entity-like spans, and detect
  repetition/catastrophic generation before treating generated text as quality
  evidence.
- Route headings, entities, lists, and resolution clauses separately from
  sentence-like English instead of applying one CoLA threshold to every
  segment.
- Calibrate any new thresholds on a larger human-labeled sample stratified by
  score and segment type; do not tune from the 24-row blind sample alone.
- Add a bilingual reference-free quality-estimation or semantic-alignment stage
  if the policy intends `accept` to mean translation quality rather than only
  monolingual fluency.
