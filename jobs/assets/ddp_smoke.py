"""Run a minimal single-node NCCL/DDP forward-backward smoke test."""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def _env_int(name: str) -> int:
    value = os.environ.get(name)
    if value is None:
        raise RuntimeError(f"missing torchrun environment variable: {name}")
    return int(value)


def main() -> None:
    rank = _env_int("RANK")
    local_rank = _env_int("LOCAL_RANK")
    world_size = _env_int("WORLD_SIZE")
    expected_world_size = int(os.environ.get("DDP_SMOKE_WORLD_SIZE", "2"))

    if world_size != expected_world_size:
        raise RuntimeError(
            f"DDP smoke expected WORLD_SIZE={expected_world_size}, got {world_size}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("DDP smoke failed: CUDA is unavailable")
    device_count = torch.cuda.device_count()
    if local_rank >= device_count:
        raise RuntimeError(
            f"DDP smoke local rank {local_rank} is not visible in device_count={device_count}"
        )

    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    backend = os.environ.get("DDP_SMOKE_BACKEND", "nccl")
    dist.init_process_group(backend=backend)
    try:
        print(
            f"rank={rank} local_rank={local_rank} world_size={world_size} "
            f"device={torch.cuda.get_device_name(device)} backend={backend}",
            flush=True,
        )

        reduced = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        expected_sum = world_size * (world_size + 1) / 2
        if reduced.item() != expected_sum:
            raise RuntimeError(
                f"all_reduce mismatch on rank {rank}: "
                f"expected {expected_sum}, got {reduced.item()}"
            )

        torch.manual_seed(1234)
        model = DistributedDataParallel(
            nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)).to(device),
            device_ids=[local_rank],
            output_device=local_rank,
        )
        inputs = torch.ones(4, 16, device=device) * (rank + 1)
        loss = model(inputs).square().mean()
        loss.backward()
        if any(parameter.grad is None for parameter in model.parameters()):
            raise RuntimeError(f"DDP smoke found a missing gradient on rank {rank}")
        torch.cuda.synchronize(device)

        checksum = torch.zeros(2, device=device)
        with torch.no_grad():
            checksum[0] = sum(parameter.detach().sum() for parameter in model.parameters())
            checksum[1] = sum(parameter.grad.detach().sum() for parameter in model.parameters())
        checksum_min = checksum.clone()
        checksum_max = checksum.clone()
        dist.all_reduce(checksum_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(checksum_max, op=dist.ReduceOp.MAX)
        if not torch.allclose(checksum_min, checksum_max, rtol=1e-5, atol=1e-6):
            raise RuntimeError(
                f"DDP parameter/gradient synchronization mismatch on rank {rank}: "
                f"min={checksum_min.tolist()} max={checksum_max.tolist()}"
            )

        dist.barrier()
        if rank == 0:
            print(
                f"ddp_smoke_ok host={socket.gethostname()} "
                f"world_size={world_size} device_count={device_count} loss={loss.item():.6f}",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
