# WMT19 Qwen vLLM Replica Scaling

## Outcome

The WMT19 `cycle_v3` production path scales across two RTX 4090 GPUs with one
independent vLLM-Omni model replica per card. The two-card run reached
`1.1866 pair/s` of hot provider capacity versus `0.6221 pair/s` on one card,
for `1.9075x` speedup and `95.4%` scaling efficiency. Generated-audio realtime
scaled from `14.3686x` to `27.9626x` (`1.9461x`).

This is the AnyDataset replica contract, not a vLLM-Omni `deploy_config`.
Each worker logged `tensor_parallel_size=1`, `world_size=1`, and `rank=0`, and
mapped one logical `cuda:0` process to physical GPU0 or GPU2. The run did not
use DDP or cross-card NCCL communication.

## Workload And Runtime

- date: 2026-08-15;
- host: Fudan `144`, RTX 4090 24 GB;
- devices: physical GPU0 for the single-card run and physical GPU0/GPU2 for
  the two-card run; the canonical producer continued independently on GPU1;
- deployed Workspace revision: `781e9aa10a069c7e050f288a97137135e89552ca`;
- engine: Qwen `cycle_v3`, vLLM-Omni 0.26, one full model per device,
  concurrency 4 per model, and `gpu_memory_utilization=0.45`;
- workload: the stable selected-input positions `[0, 64)`, pair batch 4,
  one 64-pair fragment, and no generation-token limit;
- execution: `num_workers=0`, `write_workers=1`, `write_prefetch=2`;
- isolated output:
  `/mnt/pami202/zhuyin/dynamic/debug/wmt19-qwen-vllm-replica-20260815`.

The source selection remained live during the sequential runs, so the reported
expected corpus size grew between them. Its committed prefix is append-only;
both probes processed the same first 64 selected positions. Qwen sampling
produced slightly different audio totals, which is why request throughput is
the primary matched metric and audio realtime is supporting evidence.
The single-card and two-card source text shards had the same SHA-256
`8785003b6883a91a23faf3c1230486d854801701fd0c98bc75cb62273dfd96e6`;
their target text shards likewise matched at
`bb6e7f71136bf4993b56f95115f67cf256e941cf8159ced2c04db4828caf7e0e`.

## Measurements

| Metric | One replica | Two replicas | Two / one |
| --- | ---: | ---: | ---: |
| Hot provider capacity | 0.6221 pair/s | 1.1866 pair/s | 1.9075x |
| Hot generated-audio realtime | 14.3686x | 27.9626x | 1.9461x |
| Materializer wall throughput | 0.1345 pair/s | 0.1804 pair/s | 1.3418x |
| CLI elapsed for 64 durable pairs | 492.109 s | 364.788 s | 1.3490x |
| Provider load, slowest worker | 116.873 s | 105.923 s | 0.9063x |
| Commit | 2.834 s | 3.376 s | 1.1914x |
| Peak board memory per card | 21,356 MiB | 21,100 / 20,960 MiB | n/a |
| OOM count | 0 | 0 | n/a |
| Writer backpressure | 0 s | 0 s | n/a |

The two-card hot provider rate is `sum(provider_samples) /
max(worker.provider_seconds)`, or `64 / 53.9349 s`. The corresponding
single-card rate is `64 / 102.8796 s`. The aggregate
`provider_service_samples_per_second` field is not a replica throughput metric
because it divides by the sum of worker service time.

The short-run wall-clock gain is lower than the hot gain because each process
loads a full two-stage model and the materializer pays fixed spawn, shutdown,
and commit costs. Long-lived production is therefore the intended deployment:
replicas provide nearly linear model capacity, while repeatedly launching
bounded fragments wastes most of that gain on setup.

## Durability And Operational Follow-up

Both isolated stores committed exactly one ready 64-pair segment. The two-card
run produced two 32-pair worker fragments and merged them into the canonical
`00000000-000000000000-000000000064` segment. Neither run reported an OOM,
writer backpressure, or a partial catalog entry.

Resource inspection before the benchmark found that the original canonical
producer had exited at 264 durable rows after the live upstream filter catalog
raised NFS `OSError 116: Stale file handle`. vLLM shut down normally; this was
not a model or memory failure. The canonical one-card producer was restarted
on physical GPU1 as PID `3750122`, resumed from row 264, and advanced to at
least 456 durable rows while the benchmark ran.

The canonical producer remains single-card after this measurement. A future
two-card launch should stop it only at a durable fragment boundary and restart
the same store with `CUDA_VISIBLE_DEVICES=<gpu-a>,<gpu-b>` plus
`--devices cuda:0 cuda:1`. A `deploy_config` remains available for splitting
one model instance across cards, but it is a separate deployment shape and is
not needed for replica scaling.

## Evidence

- single-card CLI report and log:
  `single/report.json`, `single/run.log` under the isolated output root;
- two-card CLI report and log:
  `dual/report.json`, `dual/run.log` under the isolated output root;
- AnyDataset run summaries:
  `/mnt/pami202/zhuyin/anydataset/logs/20260815-061814-3753697` and
  `/mnt/pami202/zhuyin/anydataset/logs/20260815-063109-3800378`;
- one-second board telemetry: `single/telemetry.csv` and
  `dual/telemetry.csv` under the isolated output root.

Generated audio, stores, telemetry, and runtime logs remain outside Git.
