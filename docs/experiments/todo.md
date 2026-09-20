# TODO

本文只记录未完成的实验与验收事项，不再建结构化 GPU 任务卡；需要提交 GPU 任务时，只在顶层
`docs/gpu-queue.md` 追加 `入口 / 命令 / 计算资源`。

- [ ] WMT19 Qwen translation-speech 物理目录清理：等 `workspace-wmt19-qwen-translation-speech-{zh-en,en-zh}`、`workspace-wmt19-qwen-speech-quality-{zh-en,en-zh}`、`workspace-wmt19-qwen-speech-{bicodec,glm4,longcat}` 全部结束、释放旧路径 fd 和 producer lock 后，把历史 `wmt19/qwen_tts/machine_translation/...` store 移到 lineage-first canonical leaf，移除过渡 symlink，并核对 status/watermark 连续性；保留无关 speaker-grid 路径和跨 NAS link。
