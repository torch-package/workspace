# TODO

## P0: Native WMT19 model_v2 filter probe

- id: workspace-wmt19-model-v2-filter-probe
- state: probe
- entry: `jobs/wmt19/filter/model_v2.sh --split 'train[:100000]' --devices cuda:0 --metrics`
- num_gpus: 1
- gpu: 1x4090-24GB
- min_vram_gb_per_gpu: unknown/probe
- preferred_hosts: 144
- estimated_hours: 1
- monitor: anydataset progress and OOM split/call counters + run-local `gpu_model_v2.csv` + `nvidia-smi`
- ready_gate: local tests and static checks pass; code pushed; optional TensorFlow/Bicleaner runtime isolated; pinned 1.85GB checkpoint available; 100k accept/review/reject audit complete
- output_root: `$ANYDATASET_HOME/cache/filters` with reports under `$DYNAMIC_HOME/debug/wmt19/model_v2`
- task: Sweep single-card batch size on 144, run the 100k raw-WMT19 probe, then audit retention, scores, flags, actual samples, throughput, utilization and peak VRAM.
