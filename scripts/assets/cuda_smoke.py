"""Verify one visible CUDA device with a real allocation and synchronization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    import socket

    import torch

    print(f"python={__import__('sys').executable}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA smoke failed: torch.cuda.is_available() is false")

    count = torch.cuda.device_count()
    print(f"device_count={count}")
    if count < 1:
        raise SystemExit("CUDA smoke failed: no CUDA devices visible")

    device = torch.device("cuda:0")
    print(f"device_0={torch.cuda.get_device_name(0)}")
    tensor = torch.ones(1, device=device)
    torch.cuda.synchronize(device)
    print(f"cuda_tensor={tensor.item():.1f}")
    print(f"cuda_smoke_ok host={socket.gethostname()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
