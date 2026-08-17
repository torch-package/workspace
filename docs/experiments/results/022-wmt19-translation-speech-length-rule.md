# WMT19 Translation-Speech Length Rule

## Outcome

The replay established a reusable generated-speech quality profile. It keeps
the pinned Whisper/UTMOS evaluator and the existing CHRF, UTMOS, and peak
amplitude thresholds, and adds two per-role bounds:

| Threshold | Value |
| --- | ---: |
| Maximum duration | 60.0 seconds |
| Maximum seconds per text unit | 1.0 |

The first rollout used the dataset-specific identity
`workspace_wmt19_translation_speech_quality_v1`. The architecture cleanup moved
the unchanged thresholds into the reusable `generated` profile with rule identity
`workspace_generated_speech_quality_v1` and content ID
`generated-speech-quality-v1:d90662fac79a76740a5ca6e83c2a7d41bbc096fc4a857caebe1fbe6c6ead6852`.
WMT19 now owns only the physical decision input identity.
Common Voice continues to use the independent unbounded
`workspace_speech_quality_v2` rule, so neither its semantics nor its decision
generation changed.

## Threshold Replay

The existing 96,099-row `zh-en` audit metrics were replayed before publishing
the rule. The old rule accepted 73,390 rows. The new duration bounds reject 220
additional unique rows, or 0.30% of the old accepted set.

For context, the old accepted distribution had a 48.4-second total-duration
P99, a 27.84-second maximum-role-duration P99, and a 0.8377
seconds-per-text-unit P99. The selected limits therefore remove the extreme
tail rather than redefining the central speech distribution.

The motivating sample was
`spec:879e8ef5593c90d4:51343`. Its source role is 102.0 seconds for 86 text
units, or 1.186047 seconds per text unit; its target role is 19.52 seconds.
Whisper segment inspection showed repeated, stretched source speech rather than
an ordinary long silence.

## Fudan Closure

Workspace `e51d90c` was deployed to the shared Fudan checkout on `121`, with
AnyDataset `24ad146` and AnyTrain `c2ffa07`. A production CLI smoke used the
published `speech_quality` runtime and the normal Qwen `cycle_v3` resource
chain. The new decision generation committed eight `zh-en` decisions, with
seven accepts and one reject, and the quality selection opened with seven rows.

The stable motivating sample was then evaluated from its exported source and
target WAVs with the same published `SpeechQualityFactory`. It was rejected
with exactly these flags:

- `source_duration_high`;
- `source_duration_per_text_unit_high`.

The measured values remained 102.0 seconds and 1.186047 seconds per text unit.
The target role remained below both limits. This proves the new bounds reject
the failure without depending on a dense selection index; the earlier value
`31675` was an index in an old selected view, not a stable physical row ID.

Evidence is under
`$DYNAMIC_HOME/debug/speech-to-speech/cycle-v3-long-sample-31675/`. The normal
CLI smoke summary is under
`$DYNAMIC_HOME/debug/wmt19-translation-speech-audit-v1/qwen-e49720b46a144097/summary.json`.

## Validation And Rollout

The local Workspace suite passed 774 tests. Ruff and BasedPyright completed
with zero findings, and `git diff --check` passed. Focused quality and WMT19
tests also passed after the final assertions.

The WMT19-specific rollout intentionally owned a new decision cache. Its rows are not reused by
the generic `generated` rule identity. At the end of the smoke,
`zh-en` coverage was 8/96,099 and `en-zh` coverage was 0/28,545. Existing
decision rows from the unbounded shared rule cannot be treated as the new
generation; both fixed prefixes must be audited before the corresponding
quality-bound training runs resume.

## Audit Lifecycle Follow-up

The first full launches did not remain active. The retained WMT19-specific log
files stopped at 2026-08-17 18:41:49 +08:00 (`zh-en`) and 18:41:53 +08:00
(`en-zh`). Neither log contains a Python traceback, CUDA OOM, or ENOSPC error.
The `zh-en` log ends at the start of a new 64-row window; `en-zh` additionally
reports multiprocessing semaphore cleanup at interpreter shutdown. Kernel and
system journal evidence was unavailable to the unprivileged account, so the
specific external signal cannot be established from retained evidence.

The obsolete WMT19-specific generation retained 1,096 `zh-en` decisions
(830 accept, 266 reject) and 1,152 `en-zh` decisions (895 accept, 257 reject).
Those rows cannot satisfy `workspace_generated_speech_quality_v1`. A bounded
current-rule audit for checkpoint evaluation subsequently published 136
`zh-en` decisions (106 accept, 30 reject); the current generic `en-zh`
generation remains at zero. No full current-rule audit is active. Future
launches must capture the process exit status in addition to PID and log path.
