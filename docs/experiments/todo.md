# Experiment TODO

## P0: WMT19 dynamic MOSS/LongCat performance probe

- id: workspace-004-wmt19-dynamic-view-performance
- state: ready
- entry: `jobs/wmt19_tts/dynamic/moss_longcat_probe.sh`
- num_gpus: 1
- gpu: 1xA100-40GB
- min_vram_gb_per_gpu: unknown/probe
- preferred_hosts: 121
- estimated_hours: 1
- monitor: JSON summary plus one-second `nvidia-smi` CSV telemetry
- ready_gate: dynamic AnyDataset and workspace commits pushed; remote shared
  checkouts clean enough for `git pull --ff-only`; pinned WMT19, MOSS, and
  LongCat assets present; selected GPU has sufficient free memory
- output_root: `$DYNAMIC_HOME/debug/wmt19_dynamic_view_performance/<run>`
- task: run the isolated `train[:4]` probe, publish the result document, then
  remove this task and its root GPU-queue row.
