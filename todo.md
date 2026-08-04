# TODO

## P0: Native WMT19 model_v1 filter

- id: workspace-wmt19-model-v1-filter
- state: probe
- entry: `jobs/wmt19/filter/model_v1.sh`
- num_gpus: 4
- gpu: 4xA100-40GB
- min_vram_gb_per_gpu: unknown/probe
- preferred_hosts: 121
- estimated_hours: unknown/probe
- monitor: anydataset run logs + `reports/model_v1/gpu_model_v1.csv` + `nvidia-smi`
- ready_gate: local tests passed; pinned dataset/models; 121 batch-size and utilization probe pending
- output_root: `$ANYDATASET_HOME/cache/filters`
- task: Probe model_v1 batch size on 121, then launch the full zh-en train filter with all four GPUs.
