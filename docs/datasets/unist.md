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
- `test` split 已确认能从该 revision 打开：`DATASET_LEN 30166`，source cache id
  `6ba3135ada6205db`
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

AnyDataset 的 UniST preset 只负责 canonical source 解析。workspace 的 `UniST().load()`
只打开已经发布的 `all-fields-nonempty-v2` 固定 selection，返回支持 `len()` 和随机访问的
map-style 读取视图；训练入口不会执行过滤 predicate，也不提供 `.raw()` 或 `.filter()`。
过滤 decision 是独立的离线发布物，不改写原始 Arrow cache。

## 自动加载

`UniST(...).load()` 首先检查已发布固定 selection 的 manifest，然后打开静态索引。首次访问仍可能
准备 `Source.HF` 的 raw source cache，但不会执行过滤扫描。selection 缺失时，入口从 workspace
GitHub Release 的版本化 `.zip` 资产下载，校验源 revision、文件大小和 SHA256 后原子写入
本地 canonical root；该仓库为 private 时，需要在运行环境中设置具有仓库读取权限的
`GH_TOKEN` 或 `GITHUB_TOKEN`，入口会通过 GitHub Release API 解析并下载 asset，不会把 token
写入 cache 或日志。下载失败会给出明确网络、权限或 release 错误。

## 离线过滤发布

过滤只允许作为显式离线 job 执行。当前 final revision 是
`all-fields-nonempty-v2`：`source_glm`、`target_glm`、`source_bicodec`、`target_bicodec`、
`bicodec_global`、`transcription`、`translation`、`src_lang` 和 `tgt_lang` 都必须存在且非空。
`status` 只读取静态 manifest；`produce` 扫描 raw Arrow rows，一次性发布完整的 `indices.u32`
selection。训练侧没有在线过滤入口：

```bash
jobs/unist/filter.sh \
  status \
  --split train
jobs/unist/filter.sh \
  produce \
  --split train \
  --revision 9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f
```

`produce` 必须在目标机器上完成并发布整个 split 后，`UniST().load()` 才会成功。当前复旦已发布
train 和 validation selection；不要把 AnyDataset 历史 filter cache 或 raw source cache 当作已发布资产。

## 资产发布

当前生产 selection 不进入 workspace Git 历史，而作为 GitHub Release 资产发布：

```text
torch-package/workspace
tag: unist-filter-all-fields-nonempty-v2
asset: unist-filter-all-fields-nonempty-v2.zip
```

使用者只需 clone workspace 并调用 `UniST().load()`，入口会自动下载并物化，不需要手动复制。
selection 二进制不应放入 workspace Git、原始 Arrow cache 或 debug 目录。

生产机完成 `produce` 后，用 package 命令生成 Release 附件：

```bash
jobs/unist/filter.sh package \
  --split train \
  --split validation \
  --output /tmp/unist-filter-all-fields-nonempty-v2.zip \
  --revision 9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f
```

然后在有 GitHub 发布权限的机器执行：

```bash
gh release create unist-filter-all-fields-nonempty-v2 \
  --target main \
  --title "UniST all-fields-nonempty-v2 selections" \
  --notes "Verified UniST train/validation selections." \
  /tmp/unist-filter-all-fields-nonempty-v2.zip
```

其他物理位置只需执行一次预取（也可完全交给 `UniST().load()` 的惰性下载）：

```bash
jobs/unist/filter.sh fetch --split train --split validation
```

Release archive 保存顶层 `manifest.json`、每个 split 的 `manifest.json` 和 `indices.u32`；
原始 Arrow cache、过滤中间文件和 debug JSONL 均不发布。
