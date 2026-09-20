# GLM 特征链重构验收

## 边界

- AnyTrain `audio.codec.glm4.features` 持有 GLM 中间特征提取、geometry、确定性和 token parity 契约；workspace 保留模型资产装配与原公开导入。
- AnyTrain `audio.codec.shards` 持有三个特征 store 的写锁、不可变分片编号、原子写入和 JSONL 提交水位；workspace store 继续校验各自的数据 schema 与 manifest。
- Emilia pre-VQ 与 teacher layers 由共同提交记录发布，恢复时只重建未发布尾部，不删除不可变分片。
- Emilia / UniST 的 pre-VQ 和 input-features 生产循环、manifest 生成移入现有 `scripts` 入口；Python 生产 API 改为 `produce(resource, ...)`，job/CLI 参数不变。完整接口见 [模块文档](../modules.md#glm-特征读取与生产边界)。

## 验证

使用 `py312`，CPU 验证结果：

- workspace：29 passed，覆盖四类资源默认构造、生产、续写、store 读写、oracle 输入、三种双 store 中断恢复，以及脚本私有导入边界。
- AnyTrain：39 passed、1 skipped，覆盖已有 GLM codec、迁移后的中间特征契约、单 store 提交中断、历史索引、重复 ID 与分片不可变性。跳过项需要 CUDA；未做真实 checkpoint/GPU 重跑。
- 两个仓库本次修改文件的 Ruff 与 basedpyright 均通过，diff whitespace 检查通过。

上述阶段遗留的脚本边界问题，已在后续 [全仓重构](repository.md) 中处理：binding 访问集中到拥有该契约的 bridge，标准库公开的 `os._exit` 单独识别。
