# Experiment TODO

## P0: WMT19 `model_v2` full-train materialization

- id: workspace-wmt19-model-v2-full-train
- state: running
- entry: `jobs/wmt19/filter/model_v2.sh --split train --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5 --batch-size 3072 --num-workers 0 --no-metrics`
- num_gpus: 6
- gpu: 6x3090-24GB
- min_vram_gb_per_gpu: 6
- preferred_hosts: 125
- host: 125
- cuda_visible_devices: 0,1,2,3,4,5
- started_at: 2026-08-06 01:15 Asia/Shanghai
- estimated_hours: about 3.1 from the bs3072 resumed launch at about 2.1k incremental scanned samples/s
- monitor: anydataset structured progress/run summaries + workspace GPU telemetry + `nvidia-smi`
- ready_gate: passed; portable shared runtime published; same-window batch sweep selected bs3072 as the highest zero-OOM tier, while bs3584 and bs4096 triggered fallback; destination has sufficient free space
- output_root: `$ANYDATASET_HOME`
- task: Monitor run `20260806-011511-52120`, resumed from 2,998,272 samples at bs3072, through completion without changing the public default or `model_v1` generations.
