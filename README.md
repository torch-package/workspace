# workspace

`workspace` 把位置、缓存和已发布资产的物理细节包装成稳定逻辑对象。普通调用方从
`zhuyin.<module>` 导入资源；生产流程使用 `python -m scripts...`；可提交任务只调用
`jobs/...` wrapper。

```python
from zhuyin.datasets.common_voice import CommonVoice
from zhuyin.datasets.wmt19 import WMT19

english = CommonVoice(language="en", split="train").load()
wmt = WMT19(split="train").with_policy().load()
```

模块职责、返回对象和最小调用见 [模块与调用入口](docs/modules.md)。数据集的完整物理契约见
[`docs/datasets/`](docs/datasets/)，环境和 job 入口见 [`docs/dev-env.md`](docs/dev-env.md) 与
[`jobs/README.md`](jobs/README.md)。

本仓库不提供顶层聚合导出。应使用 `zhuyin.datasets.wmt19.WMT19` 等二级模块入口，不从
`zhuyin` 或 `zhuyin.datasets` 导入具体资源。
