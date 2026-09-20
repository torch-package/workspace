# US A100 两卡 DDP smoke

## 结论

美国 `video-a100` 项目的单节点两卡 A100 可以运行 NCCL/DDP。使用
`NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo` 规避该 Pod 的默认网络接口探测后，
`torchrun` 完成了两 rank 的 NCCL 初始化、跨 rank `all_reduce`、DDP
forward/backward、梯度和参数校验。

默认 NCCL 环境没有通过：同一节点、同样的两张 A100 上，NCCL 报
`Bootstrap : no socket interface found`，随后 rank 0 报 `ncclInternalError`，
rank 1 因 store connection reset 退出。这是平台容器内默认 IB/socket 配置问题，
不是 CUDA 可见性或 DDP Python 入口问题；该节点没有据此加入排除列表。

## 成功证据

- Job `65060` / Pod `14210776`，节点 `scl-c26-r11-svr03`，状态 `Succeeded` / `Completed`。
- MLP detail 确认 `Cluster=A100`、`InstanceType=A100-8GPU-2x200GNIC`、`GPUClaimNumber=2`。
- 日志报告 `rank=0` 和 `rank=1`，均为 `world_size=2`、`NVIDIA A100-PCIE-40GB`；
  `device_count=2`。
- NCCL 日志报告 `Using network Socket`、`Bootstrap : Using lo:127.0.0.1`、
  两个 rank `Init COMPLETE`，并建立 P2P/IPC 通道。
- 最终 marker：`ddp_smoke_ok ... world_size=2 device_count=2 loss=0.045329`。

完整日志：
[`Job 65060 Grafana`](https://grafana.mlp.corp.zoom.com/d/cerjhqnu2djwgb/mlp-v2-user-log?from=now-2d&to=now&var-searchable_pattern=&var-namespace=video&var-app=pytorchjob-video-a100-ddp-2g-smoke-eo2z-yin-zhu.%2A&refresh=15m)

## 失败尝试

- Job `65048`：wrapper 使用了该镜像不接受的 `--nproc-per-node=2`，平台日志明确报 `unrecognized arguments`；已终止并清理。
- Job `65055`：修正参数后，默认 NCCL 在同一节点的两卡初始化失败，日志为 `NCCL version 2.12.10`、`Bootstrap : no socket interface found` 和 `NCCL internal error`；已终止并清理。

## 复现

```bash
jobs/assets/ddp_smoke.sh
```

US 提交适配器为 `jobs/assets/ddp_smoke_us.yaml` 或
`jobs/assets/ddp_smoke_us_api.json`；当前 US smoke 配置显式启用单机 loopback
NCCL bootstrap。代码 revision：`4e1ea10`。
