# Common Voice LongCat 6-GPU Throughput and Resume

## Objective

Measure the Common Voice LongCat materializer on all six RTX 3090 GPUs on
Fudan host `125`. The probe must identify the top-level reader, provider, and
writer boundary costs and prove that a restarted multi-device write reuses its
staging prefix.

## Environment

- Host: Fudan `125`, six RTX 3090 24 GB GPUs.
- Runtime: shared `py312-cu129` venv with the shared LongCat cache explicitly
  selected through `HF_HOME`.
- Source: Common Voice `train`, 1,177,171 samples.
- Output: an isolated `$DYNAMIC_HOME/debug/common_voice_longcat_probe_20260808`
  staging root, never the canonical store.
- Materializer: six devices, batch size 8, commit size 64, reader workers 0,
  writer workers 1, and `finalize=false`.

## Method

1. Write target prefix `0:600` into a fresh staging root.
2. Start a new process against the same root with target prefix `0:1200`.
3. Require the second run to report 600 resumed samples, process exactly 600
   new samples, and finish with 1,200 completed samples.
4. Record `materializer_worker_summary`, `materializer_run_summary`, and
   two-second `nvidia-smi` telemetry for both runs.
5. Read the current canonical catalog without modifying it and evaluate the
   existing 10,000-sample snapshot cadence against measured startup and service
   costs.

## Acceptance

- Six worker summaries and one run summary are emitted per materializing run.
- Both runs finish without OOM or writer backpressure.
- Resume reuses the first 600 indexes rather than recomputing them.
- Reader and writer rates are separated from provider load and service time.
- The canonical 10,000-sample snapshot remains unchanged.

## Interpretation Boundary

Two 600-sample windows establish lifecycle, resume, and boundary bottlenecks.
They do not establish a precise full-corpus ETA because provider service rate
can vary by input window and host state. Snapshot time estimates are therefore
reported as a range, not a single production SLA.
