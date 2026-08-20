# UniST

`zhuyin.datasets.unist` 提供上游 UniST 英中配对 codec-token 数据入口，并复用 AnyDataset 的 UniST
preset 处理 split 校验和 canonical sample 映射：

```python
from zhuyin.datasets.unist import UniST

train = UniST().load()
validation = UniST(split="validation").load()
test = UniST(split="test").load()
pinned = UniST(revision="<hub-commit>").load()
```

## 默认契约

- 默认 split：`train`
- 可用 split：`train`、`validation`、`test`
- 默认 revision：`9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f`
- 文本语言：`eng -> en`、`cmn -> zh`

每条样本是标准 `anydataset.Sample`：

```text
(Role.SOURCE, Modality.TEXT)  -> TextView.TEXT, TextMeta.LANG
(Role.SOURCE, Modality.AUDIO) -> AudioView.GLM4/BICODEC
(Role.TARGET, Modality.TEXT)  -> TextView.TEXT, TextMeta.LANG
(Role.TARGET, Modality.AUDIO) -> AudioView.GLM4/BICODEC
```

`AudioView.GLM4` 是 `[frames, 1]` 的 token tensor。`AudioView.BICODEC` 包含 role-specific
`semantic` stream 和 source/target 共用的 `global` stream；UniST 不提供 waveform，入口也不会从
token 推断 waveform 或 duration。

`UniST` 是 frozen resource，只暴露逻辑 split 和 revision。上游 repository、字段映射、cache 目录
和加载选项均由 loader 与 AnyDataset preset 私有维护；公开入口不接受 repository、
`**load_options` 或专用 root。

AnyDataset 的 UniST preset 只负责 canonical source 解析，并保留原始行（包括
`target_bicodec` 为 null 或空序列的行）。workspace 的 `UniST().load()` 默认应用
`target-bicodec-nonempty-v1` CPU 过滤器，返回不含空 target 样本的读取视图；
`.raw()` 可显式获取完整原始行集合。过滤只投影索引，不改写原始 Arrow cache。

## 自动加载

`UniST(...).load()` 构造惰性 map-style 数据集和过滤索引。首次执行 `len(dataset)`、索引或迭代时，
`Source.HF` 从 `cmots/UniST` 准备所选 split，并写入
`$ANYDATASET_HOME/cache/sources/<spec-id>`；后续访问复用同一 source cache。Hub endpoint、token 和
download policy 由运行环境控制；入口不会静默切换镜像或本地兼容布局。

## CPU 过滤扫描

需要核对现有 source cache 时，可运行 `jobs/unist/filter.sh`。它只读取 raw Arrow rows，输出
每个 split 的总数、保留数和剔除数；指定 `--bad-output` 时另写被剔除行的 JSONL，不改写 source cache：

```bash
jobs/unist/filter.sh \
  --output /share5_video/users/yin.zhu/debug/unist-filter-summary.jsonl \
  --bad-output /share5_video/users/yin.zhu/debug/unist-filter-bad-rows.jsonl
```
