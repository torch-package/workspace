# WMT19 CosyVoice vLLM Concurrency

## Outcome

Use `load_vllm=True, max_concurrency=4` as the production starting point for
both CosyVoice2 and CosyVoice3 on a dedicated RTX 4090 D. The upstream public
API remains scalar: AnyTrain submits independent requests concurrently so
vLLM can dynamically batch only the LLM stage. Flow and HiFT still decode each
request separately, so increasing concurrency beyond 4 adds contention rather
than end-to-end batch efficiency.

Across the two measured runs for concurrency 2 and 4, CosyVoice2 improved from
`0.6622` to `0.6988 pair/s` at concurrency 4 (5.5%), while CosyVoice3 improved
from `0.8024` to `0.9002 pair/s` (12.2%). The first CosyVoice2 sweep was nearly
tied, but its repeat favored 4. Concurrency 8 regressed in both primary sweeps:
CosyVoice2 fell to `0.5211 pair/s` and CosyVoice3 to `0.6403 pair/s`.

The largest observed concurrency-4 board-memory peaks were 8,787 MiB for
CosyVoice2 and 10,515 MiB for CosyVoice3. Both leave substantial capacity on a
24,564 MiB card. This result establishes a throughput default, not a quality
comparison between model versions.

CosyVoice3 same-store materialization is also validated on two RTX 4090 D
cards after isolating the complete AnyDataset worker before process startup.
On the matched 128-pair prefix, two cards provided `1.3098 pair/s` of summed
hot provider capacity, `1.916x` the single-card rate and 95.8% two-card
efficiency. End-to-end materializer wall time improved from 290.33 to 193.34
seconds (`1.502x`) because provider loading, fragment writing and final commit
remain fixed or partly serial costs. The production recommendation is therefore
two cards for long prefixes; short bounded calls should stay on one card unless
capacity matters more than launch latency.

A separate real provider smoke passed the complete Workspace -> AnyDataset ->
AnyTrain route. `CosyVoiceProviderFactory` constructed a
`PairedCosyVoiceTTSProvider`, which generated a two-item source batch and then
used those generated waveforms as aligned references for the target batch.
All four outputs were valid 24 kHz waveforms. Model/provider loading took
54.38 seconds and the two paired requests took 3.69 seconds after loading.

## Workload

The sweep ran on Fudan `145`, physical GPU6, an NVIDIA GeForce RTX 4090 D with
24,564 MiB. GPU6 was isolated for the process, although other GPUs on the host
were active. Each point used the same eight paired source/target texts and
produced 16 waveforms in two phases. Timing begins after model loading and one
warmup request; CUDA synchronization brackets each phase.

Runtime and source revisions:

- runtime: `py312-cu128-cosyvoice-vllm`, Python 3.12.13, Torch
  `2.8.0+cu128`, CUDA 12.8, Transformers 4.57.1, vLLM 0.11.0 and ONNX
  Runtime GPU 1.20.2;
- Workspace: `4b24332a3819dc94644851317c33a15d0e063a3c`;
- AnyDataset: `c7fd1df179a40eaedcf2a793be5c2bf6fd97d19f`;
- AnyTrain: `6855cb226452ca0f6faca44ca2faca60d8455d53`;
- CosyVoice upstream: `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`;
- CosyVoice2 model revision:
  `eec1ae6c79877dbd9379285cf8789c9e0879293d`;
- CosyVoice3 model revision:
  `29e01c4e8d000f4bcd70751be16fa94bf3d85a18`;
- prompt SHA256:
  `c7b31d6dbe7cc6a716dded00550db5b50940bf209e424e4ad207b12e657c8ff6`.

`pip check` passed in the runtime. CosyVoice2 load time was 68.78 and 84.26
seconds in its two processes; CosyVoice3 load time was 42.24 and 50.61
seconds. Production jobs should therefore keep one provider resident across a
long prefix rather than repeatedly loading it for short fragments.

## Primary Sweep

| Version | Concurrency | Wall s | Pair/s | Audio realtime | Peak board MiB | Mean GPU util. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CosyVoice2 | 1 | 16.53 | 0.4839 | 7.324x | 8,467 | 49.2% |
| CosyVoice2 | 2 | 11.94 | 0.6702 | 10.200x | 8,587 | 62.5% |
| CosyVoice2 | 4 | 12.03 | 0.6650 | 9.773x | 8,713 | 46.9% |
| CosyVoice2 | 8 | 15.35 | 0.5211 | 7.563x | 8,963 | 29.1% |
| CosyVoice3 | 1 | 13.95 | 0.5733 | 7.458x | 9,227 | 64.0% |
| CosyVoice3 | 2 | 10.02 | 0.7983 | 10.175x | 9,287 | 76.5% |
| CosyVoice3 | 4 | 8.75 | 0.9138 | 10.879x | 10,515 | 71.6% |
| CosyVoice3 | 8 | 12.49 | 0.6403 | 8.352x | 10,919 | 39.6% |

Generated duration varies because inference is sampled, so pair/s is the
primary request-throughput measure and audio realtime is a supporting measure.
The lower utilization at concurrency 8 matches host-side Flow/HiFT and thread
contention rather than a memory limit.

## Repeat

| Version | Concurrency | Pair/s | Audio realtime | Peak board MiB |
| --- | ---: | ---: | ---: | ---: |
| CosyVoice2 | 2 | 0.6542 | 10.257x | 8,569 |
| CosyVoice2 | 4 | 0.7326 | 11.355x | 8,787 |
| CosyVoice3 | 2 | 0.8065 | 10.114x | 10,277 |
| CosyVoice3 | 4 | 0.8866 | 10.989x | 10,441 |

## Two-GPU Data Parallel Follow-Up

Two independent Workspace -> AnyDataset -> AnyTrain provider processes were
launched on physical GPU6 and GPU7. Each process saw exactly one card through
its own `CUDA_VISIBLE_DEVICES`, loaded one CosyVoice3 provider, used
`max_concurrency=4`, warmed up one pair, and then generated the same eight-pair
workload. The dual-card result contains 16 total pairs; aggregate throughput is
computed against the slower worker's measured generation interval.

| Trial | Single pair/s | Dual pair/s | Speedup | Two-GPU efficiency | Dual audio realtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.9071 | 1.5463 | 1.705x | 85.2% | 16.793x |
| B, fixed seed | 0.9876 | 1.8315 | 1.854x | 92.7% | 19.753x |
| Mean | 0.9474 | 1.6889 | 1.783x | 89.1% | n/a |

In the fixed-seed trial the two workers reached 0.9157 and 0.9249 pair/s, so
device load was balanced. Single-card audio realtime was 10.844x; the dual
value was 1.821x higher. Cold launch wall time increased from 67.36 to 70.30
seconds because the providers loaded concurrently. Peak board memory was
10,579 MiB for the single run and 10,587 MiB on each card in the dual run.

This establishes real aggregate throughput scaling for process-level data
parallelism. It does not make one request faster. The two observed speedups
span 1.70x--1.85x; use about 1.78x per card pair for capacity planning until a
longer-prefix repeat narrows run-to-run variance.

### Same-Store Materializer

The final matched comparison used the first 128 WMT19 translation pairs and
generated 256 waveforms per run. Both runs used batch 4, concurrency 4, no
reader workers and one fragment writer per materializer worker. The source was
growing between launches, but indexes 0--127 were already committed and did not
change. Generated audio duration differed by only 1.2%: 2,517.88 seconds on one
card and 2,548.44 seconds on two.

| Metric | 1 x RTX 4090 D | 2 x RTX 4090 D | Two-card scaling |
| --- | ---: | ---: | ---: |
| AnyDataset wall | 290.33s | 193.34s | 1.502x |
| Wall pair/s | 0.4409 | 0.6620 | 1.502x |
| Max provider load | 48.59s | 51.67s | n/a |
| Hot provider pair/s | 0.6836 | 1.3098 | 1.916x |
| Hot audio realtime | 13.447x | 26.074x | 1.939x |
| Peak board memory / card | 11,699 MiB | 11,757 / 11,711 MiB | n/a |
| Mean active SM / card | 55.9% | 52.0% / 50.8% | n/a |
| OOM count | 0 | 0 | n/a |

The dual hot rates are the sum of the two simultaneously resident worker
service rates. They were 0.6620 and 0.6478 pair/s, and their audio realtime
rates were 13.042x and 13.033x. This is the production-capacity measure; the
generic aggregate summary divides by summed device service seconds and is not
a multi-device wall-throughput counter. Two-card hot efficiency was 95.8% by
pair rate and 97.0% by generated audio duration. End-to-end efficiency was
75.1% because the 128-pair probe still paid about 52 seconds of cold loading,
34 seconds of summed fragment writing and 21 seconds of final commit work.

The complete process mapping was also balanced. Materializer worker 2740415
and vLLM engine-core 2741205 were resident only on physical GPU6; worker
2740416 and engine-core 2741204 were resident only on physical GPU7. During
the 150 telemetry samples where both cards held a provider, their peaks were
11,757 and 11,711 MiB. Both returned to 18 MiB after exit.

This path uses Workspace `4b24332a3819dc94644851317c33a15d0e063a3c`,
AnyDataset `5989c2fb6cbb0970912d9488bd4622ba773eb546`, AnyTrain
`888c74a4768a72323302a6a81825bfd06a46c706` and CosyVoice upstream
`074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`. The parent process exposed
physical GPU6/7, while the public materializer assignment remained
`("cuda:0", "cuda:1")`. AnyDataset mapped each spawned local CUDA worker to
process-local `cuda:0`; the original assignment remains in logs and summaries.

Two earlier diagnostics remain useful failure evidence. Before engine-core
isolation, both vLLM children selected GPU6 and board memory peaked at
21,637/371 MiB. Isolating only the engine-core moved those children correctly,
but the second complete provider worker still initialized on GPU6; that run
peaked at 17,766/5,967 MiB. Narrowing visibility at the AnyDataset outer-worker
spawn boundary produced the balanced result above. Local CUDA multi-worker
materialization consequently requires `process_start_method="spawn"`; fork and
forkserver are rejected instead of silently losing isolation.

## Runtime Boundaries

The ModelScope lookup for `pengzhendong/wetext` returned HTTP 403 because the
runtime has no ModelScope authentication token. Upstream logged that no text
frontend was available and continued with basic normalization. The throughput
numbers therefore describe that fallback path; text-front-end availability
must be held constant when comparing a future run.

Three integration failures were resolved before measurement. The vLLM spawned
engine-core process now discovers AnyTrain's CosyVoice2 architecture through a
`general_plugins` entry point. Path references pass through directly, while
in-memory waveforms use request-scoped temporary files that remain alive until
the upstream generator is consumed. CosyVoice3 also adds its required
`You are a helpful assistant.<|endofprompt|>` prefix inside AnyTrain. The stale
706 MiB derived CosyVoice2 `vllm/` export was deleted and regenerated with the
correct `CosyVoice2ForCausalLM` architecture; it was cache-derived data, not a
source artifact.

The provider smoke also confirmed that vLLM must be launched from a real
Python file guarded by `if __name__ == "__main__"`; stdin execution cannot be
re-imported by multiprocessing `spawn`. ONNX Runtime GPU additionally requires
the runtime's `site-packages/nvidia/*/lib` directories on `LD_LIBRARY_PATH`.

## Evidence

Artifacts are under
`$DYNAMIC_HOME/debug/wmt19-cosyvoice-vllm-concurrency` on Fudan `145`:

- primary reports: `cosyvoice2.json` and `cosyvoice3.json`;
- repeat reports: `cosyvoice2-repeat.json` and `cosyvoice3-repeat.json`;
- matching process logs use the same basenames with `.log`;
- the real provider smoke entry is `provider-smoke.py`;
- the non-isolated materializer diagnostic is under
  `multigpu-2gpu-20260811-b`;
- the engine-only isolation diagnostic is under
  `same-store-isolated-2gpu-20260811-f`;
- the complete 16-pair worker-isolation smoke is under
  `same-store-isolated-2gpu-20260811-g`;
- the matched 128-pair same-store and single-card runs are under
  `same-store-isolated-2gpu-20260811-h` and
  `materializer-1gpu-128-20260811-i`;
- matched isolated process reports and telemetry are under
  `isolated-{1gpu,2gpu}-20260811` and
  `isolated-seeded-{1gpu,2gpu}-20260811*`.

The prompt used by all runs is
`$DYNAMIC_HOME/repos/CosyVoice/asset/zero_shot_prompt.wav`. MFU is not reported:
this is composite sampled inference and there is no validated per-request FLOP
model spanning vLLM, Flow and HiFT.
