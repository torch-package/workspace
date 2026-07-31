# Fudan Remote Runbook

这份文档记录 workspace 在复旦共享机器上的内部运行约定。它可以写具体挂载、host
选择、GPU 观察和调参结论；这些内容不进入公开 loader，也不进入 third_party/anydataset
的通用文档。

## Documentation Boundary

Qwen-TTS / WMT19 role-speaker 数据集的生产经验放在 workspace：

- workspace 负责 WMT19 数据根、Qwen-TTS speaker/role 展开、Opus store、复旦 /mnt
  路径、job wrapper 和本项目推荐默认值。
- anydataset 只负责通用 materializer、speaker grid、batch fallback、reader/writer
  参数语义等跨项目契约。
- 只有当结论不再依赖 Qwen、WMT19、复旦挂载或具体 GPU 时，才把它抽到
  third_party/anydataset 文档；不要在 anydataset 文档里写 /mnt/pami*、121/125/144
  或 workspace dataset 名。

## Remote Shell

远程 job 和排查默认走 bash：

~~~bash
ssh -o IPQoS=none -o BatchMode=yes -o ConnectTimeout=30 121 'bash -lc "..."'
~~~

不要用 zsh source jobs/env.sh；该入口按 bash 编写，并且会激活 conda、设置
PYTHONPATH、cache 和 Fudan dataset home。SSH 连接 121/125/144 时优先带
-o IPQoS=none，避免交互连接偶发卡住。

## Storage

Qwen-TTS 大 store 默认放到容量更大的 /mnt/pami201：

~~~bash
export WMT19_QWEN_TTS_DATASETS_HOME=/mnt/pami201/zhuyin/datasets
~~~

当前 WMT19 大 root 使用：

~~~text
/mnt/pami201/zhuyin/datasets/wmt19_tts_chunks_500k_schema3/chunk-000000
~~~

这个 root 已验证 train 可取 10,000 条样本。/mnt/pami202 容量紧张，只适合代码
checkout、日志和 debug 输出；不要把正式 Qwen-TTS audio store 写到 /mnt/pami202。

## Qwen-TTS WMT19 Role-Speaker Job

生产入口：

~~~bash
LOCATION=fudan \
CUDA_VISIBLE_DEVICES=3 \
WMT19_QWEN_TTS_DATASETS_HOME=/mnt/pami201/zhuyin/datasets \
WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT=/mnt/pami201/zhuyin/datasets/wmt19_qwen_tts_role_speaker/train_0_10000_fa2_bs32_nw4_121 \
WMT19_QWEN_TTS_BATCH_SIZE=32 \
WMT19_QWEN_TTS_NUM_WORKERS=4 \
WMT19_QWEN_TTS_WRITE_WORKERS=2 \
WMT19_QWEN_TTS_WRITE_PREFETCH=4 \
WMT19_QWEN_TTS_COMMIT_SAMPLES=64 \
jobs/wmt19_tts/qwen_role_speaker/base.sh \
  --attn-implementation flash_attention_2
~~~

默认规模是 10,000 条 WMT19 source sample。source/target × vivian/ryan 后会生成
40,000 条 flat audio。正式输出使用 Ogg/Opus file view，默认压缩级别 0.8；如只追求写入速度，
Opus 压缩级别 0.3 略快，但存储体积会稍大。

121 的 A100-PCIE-40GB 上当前推荐高吞吐配置是：

~~~text
batch_size=32
num_workers=4
prefetch_factor=2
write_workers=2
write_prefetch=4
commit_samples=64
attn_implementation=flash_attention_2
dtype=bfloat16
audio_format=opus
~~~

这个配置在单张 A100 40GB 上接近显存上限，观察到约 38.7/40GB。不要把 40GB A100 的
默认 batch 继续盲目推到 48/64；如果要试，先在非正式 GPU 上用至少 64 条样本的小 sweep
验证 OOM fallback 和实际吞吐。

## Tuning Notes

调 batch size 时，测试 limit 必须至少覆盖几个完整 batch；limit=8 不能说明 bs16 或
bs32 的真实吞吐。

121 上已跑过的有效 sweep：

| Test | Time | Conclusion |
| --- | ---: | --- |
| limit=32, bs8, nw4 | 218.6s | batch 未充分利用 GPU |
| limit=32, bs16, nw4 | 134.3s | 明显快于 bs8 |
| limit=32, bs16, nw24 | 134.0s | num_workers=24 相比 4 无有效提升 |
| limit=64, bs16, nw4 | 221.4s | 稳定但不够快 |
| limit=64, bs24, nw4 | 196.0s | 有提升 |
| limit=64, bs32, nw4 | 144.6s | 当前最佳 |

解释：

- num_workers 不是主瓶颈；reader 通常已经领先 provider，nw24 与 nw4 差异很小。
- write_workers=2 比 write_workers=4 更稳更快，避免 Opus 写入和 NAS flush 过度竞争。
- 低 GPU 利用率主要来自 Qwen-TTS autoregressive generate/provider，本质上不是 reader
  worker 不够；batch size 是最有效的第一杠杆。
- anydataset 的 batch OOM fallback 只能处理模型已加载后的生成 batch OOM；如果 GPU 在
  model load 阶段已经被其他进程占满，fallback 不会救，需要先换干净 GPU。

## Monitoring

运行中正式 store 先看 hidden resume，而不是等最终输出目录完成：

~~~bash
ssh -o IPQoS=none -o BatchMode=yes -o ConnectTimeout=30 121 'bash -lc '\''
ps -p 3540737 -o pid,stat,etime,cmd || true
tail -100 /mnt/pami202/zhuyin/dynamic/debug/qwen_tts_jobs/wmt19_qwen_tts_10k_opus_fa2_bs32_nw4_121_gpu3_20260731.log
wc -l /mnt/pami201/zhuyin/datasets/wmt19_qwen_tts_role_speaker/.train_0_10000_fa2_bs32_nw4_121.resume/fragments/.completed-indexes.jsonl 2>/dev/null || true
nvidia-smi -i 3
'\'''
~~~

日志里 /bin/sh: 1: sox: not found 目前只是 warning；Qwen-TTS/Opus store 能继续生成。若
后续需要依赖 sox CLI，再在对应 conda/runtime family 中显式安装并记录版本。
