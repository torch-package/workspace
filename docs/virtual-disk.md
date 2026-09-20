# 全量云盘与 virtual disk 片段

本文记录"全量数据放云盘、计算机只保留片段"的存储契约。落地的是
[`anydataset.virtual_disk.VirtualDisk`](../../third_party/anydataset/docs/virtual_disk.md)
这个三槽环，workspace 只负责资产声明、片段目录（chunk catalog）和入口解析，不再新增缓存管理器。

## 已定决策

1. **全量入口与片段入口并存**：每个数据族有全量 store（云盘挂载）和本机固定 ring 两条资产；
   同一个入口服务两条资产，靠资产声明和 `parameters` 区分（见
   [`modules.md`](modules.md) 的资产入口契约）。
2. **入口解析顺序**：显式 `root` > `STATIC_HOME` / `DYNAMIC_HOME` > YAML 默认。全量入口可读就
   直接读全量；不可读时走 ring：按 chunk catalog 取片段、stage 进 ring、租约读 active slot。
   "可读"由全量 store 的 catalog/manifest 判定，不用 `Path.exists()` 去探云盘挂载。
3. **chunk catalog 由物化 job 发布**：全量 store 旁边常驻一份 `chunks.json`，记录每个 chunk 的
   revision、行数、digest 和覆盖的全局 index 范围；入口和 prefetch 只从它解析，不猜顺序。
4. **shuffle 语义**：训练只承诺 chunk 内 / rank-local shuffle，并跨 epoch 轮换 chunk，长期覆盖
   全量；没有片段时不做全局 shuffle 承诺（上游 manifest 不完整时会等待或明确失败，不会退回
   有序 warmup）。实现复用上游 `dataset.batching(shuffle=True)` 与 rank-local groups，不新写
   sampler。
5. **写回全量只由独立 job 做**：训练/读取入口不写全量；需要把片段并入全量时由专门的
   import/materialize job 走 store writer 的原子发布，目标不可写时明确报错。
6. **ring 是每台机器固定的缓存区**：多个 job 共享同一个 ring，用租约协调；
   `slot_bytes` 等部署参数写在资产 `parameters` 里，训练行为参数仍留在 job / config。
7. **ring 入口是 `zhuyin.virtual_disk.open_ring`**：签名
   `open_ring(family, *, slot_bytes: int | None = None)`，`family` 由调用方显式传入；
   `slot_bytes` 可选，给了就要求正数，不给就用上游 `VirtualDisk` 默认值。它只解析两条资产、
   建立并校验 symlink 布局、核对已提交 payload、然后打开上游 `VirtualDisk`。
8. **不需要固定 slot 大小**：slot-0/1 是默认可清理的一次性缓存，`slot_bytes` 只是防手滑的
   guardrail，不是预留或配额承诺；真正的存储策略是"slot-0/1 可随时清空，slot-2 永久"。
   workspace 不会主动清空或删除 slot，清空可能发生在带外，入口负责把 state 和磁盘现状对齐。
9. **cost 复用默认关闭**：ring 的 cost 复用默认 off，按数据族显式 opt-in
   `CostReuse.SAMPLE_IDENTITY`；不做全局或跨族默认复用。
10. **首个 smoke 规模**：4 GiB guardrail + 一个小 chunk，先验证双路径读写和轮换，再谈生产配额。

## 资产声明

```yaml
# ring root（state + slot-2）在永久 home；family 由调用方给出，slot_bytes 可选 guardrail。
virtual_disk/home:
  parent: static
  relative: anydataset/virtual_disk
  entrance: zhuyin.virtual_disk.open_ring
  parameters: {family: null, slot_bytes: null}

# slot-0 / slot-1 的物理位置在 dynamic/scratch home；同一个入口负责建立 split。
virtual_disk/scratch:
  parent: dynamic
  relative: anydataset/virtual_disk
  entrance: zhuyin.virtual_disk.open_ring
  parameters: {family: null}

# 每个数据族另有一条全量资产（location 用绝对 relative 指向云盘挂载点）
<family>/full:
  parent: static
  relative: datasets/<family>
  entrance: zhuyin.datasets.<family>.<Entry>
  parameters: {...}
```

全量资产只在拥有云盘挂载的 location 上声明路径；其他 location 解析它会明确报错，然后入口按
第 2 条走 ring。ring 的槽位布局、配额（按 apparent size）和 `state.json` / `state.lock`
由上游 `VirtualDisk` 拥有，这里不重复描述；`slot_bytes` 省略时用上游默认值。

## 布局校验

ring root 必须放在永久 home，slot-0 / slot-1 必须放在 scratch/dynamic home。落地方式是在
permanent root 下把 `slot-0` / `slot-1` 建成指向 `<scratch>/slot-<i>` 的目录 symlink：
`rotate()` 只在 `state.json` 里交换角色并清空 `<slot>/data`，不会替换 slot 目录本身，所以
两次轮换后 symlink 依然存在，payload 始终写在 scratch home。`slot-2`（metadata / cost）保持
permanent root 下的真实目录。

`open_ring` 负责建立、校验并对齐这个 split：

- slot 目录缺失时创建 symlink；重复打开同一个族是幂等的，复用已有 symlink 和 state，不清空任何
  东西。
- slot 路径上已是真实目录或文件，或已有 symlink 指向别处时，`open_ring` 直接报错，信息里给出
  路径、期望的 target 和修复命令，并且**不自动删除已有路径**。
- 报错信息明确写出 ring 拒绝把 staged 数据写进 permanent home，避免 payload 悄悄落在永久盘上。

因为 slot-0/1 是一次性缓存，可能被带外清空，`open_ring` 在打开磁盘后还会用 `disk.status()`
把持久化 state 和磁盘现状对齐：

- state 声称某个 slot 处于 `active` / `ready` 并持有某个 chunk，但该 slot 的 `<slot>/data` 缺失
  或为空时，抛 `RingScratchClearedError`（继承上游 `VirtualDiskError`，所以既有的
  `except VirtualDiskError` 仍然生效），信息里给出 family、chunk id 和路径，要求调用方重新
  stage 该 chunk。
- 没有 `active` / `ready` chunk 的空 scratch 直接重建为空目录，不报错；处于 `stale` /
  `staging` 的 slot 也不会被误判（另一个进程可能正在 stage）。
- `open_ring` 不自己改写 `state.json`，也不删除任何东西；下一次正常 stage→rotate 会修掉过期的
  角色状态。

## chunk catalog

`<full>/chunks.json`：

```json
{
  "schema": 1,
  "family": "emilia",
  "order": "sample_id",
  "total_rows": 1234,
  "chunks": [
    {"revision": "shard-000", "rows": 700, "digest": "<64 hex>", "first_index": 0, "last_index": 699},
    {"revision": "shard-001", "rows": 534, "digest": "<64 hex>", "first_index": 700, "last_index": 1233}
  ]
}
```

- `order` 是该族稳定全局顺序的名字；index 就是这个顺序里的位置，`sample_id` 由既有 store 契约
  提供，入口不重新编号。
- chunk 必须按 index 升序、连续、不重叠地覆盖 `0..total_rows-1`；每个 chunk 的 `rows` 必须等于
  自己覆盖的区间长度，`digest` 必须能校验片段内容。校验失败一律明确报错，不做兼容回退。
- 读取入口：`zhuyin.chunks.load_chunk_catalog(root)` / `chunks_for(catalog, first, last)`。

### 发布

物化 job 调用 `zhuyin.chunks.publish_chunk_catalog(root, family=..., order=..., chunks=...)`
原子发布：先用与读取完全相同的校验路径验证整份文档，再在 `chunks.json` 同目录写临时文件、
flush + fsync，最后 `os.replace` 一次替换。校验失败或写入中途失败都不会留下半份 `chunks.json`，
也不会覆盖已有的有效 catalog；`total_rows` 省略时由连续的 chunk 覆盖推导。

命令行入口是 [`scripts/anydataset_store/publish_chunks.py`](../../scripts/anydataset_store/publish_chunks.py)：

```bash
python -m scripts.anydataset_store.publish_chunks \
  --root <full-store> --family <family> --order sample_id --chunk-bytes <bytes>
```

它用 store 自己的 manifest 枚举 shard（`anydataset.store.manifest.io.read_view_manifest` 取每个
shard 的全局行区间，`anydataset.store.paths.view_shard_path` 定位 shard 文件），把连续 shard
按 `--chunk-bytes` 合并成 chunk；比 `--chunk-bytes` 还大的单个 shard 自成一块。chunk 的 digest 是
该块 shard 文件字节在 catalog 顺序下的 SHA-256。**不新增 shard/index 格式，也不手工解析 store
内部文件**：行区间、顺序和字节数都来自 store 自己发布的 manifest 和 shard 文件；多视图 store
要求各视图使用同一套 shard 行边界，否则明确报错。`--source` 用于检查与 catalog 目标不同的
store root，`--dry-run` 只打印计划不写文件。所有路径都来自参数（由调用 job / assets 解析），
脚本里没有 location 专属路径。

## 生命周期与错误

- prefetch 下一个 chunk 与消费当前 chunk 并发；`rotate()` 只在训练侧没有活跃租约的
  batch/epoch 边界调用。
- `rotate()` 遇到活跃 reader 抛 `VirtualDiskBusyError`：在安全点重试，不强制轮换、不静默驱逐。
- 配额不足抛容量错误并保留 scratch；stage/rotate 失败不发布 ready 状态。
- 片段 cost 写进固定槽位（slot-2）的 cost backend；复用默认关闭，按族显式 opt-in
  `CostReuse.SAMPLE_IDENTITY` 后才按 ID 复用，不重算；长度分桶 batching 直接消费。
- run lineage 记录本次读的是全量还是哪个 chunk revision，便于复现。

## 状态

- [x] 决策与契约（本文）
- [x] chunk catalog 读取与校验（`src/zhuyin/chunks.py`）
- [x] chunk catalog 原子发布 writer（`src/zhuyin/chunks.py` 的 `publish_chunk_catalog`）
- [x] shard 枚举 + 分组发布入口（`scripts/anydataset_store/publish_chunks.py`）
- [x] ring 入口：symlink 布局 + 打开（`src/zhuyin/virtual_disk.py`）
- [ ] 物化 job 接线：调用发布入口并与片段一起产出 `chunks.json`
- [ ] 入口接线：loader 侧"全量可读 → 全量；否则 ring 片段"
- [ ] 训练 smoke：一个族的全量/ring 双路径 + chunk-local shuffle + 跨 epoch 轮换
