#!/usr/bin/env python3
"""Download the original Emilia English and Chinese dataset shards.

This job intentionally addresses ``Emilia/EN`` and ``Emilia/ZH`` only.  The
``Emilia-YODAS`` namespace is not part of this download.  Materialization is
non-streaming so that the resulting dataset is available from the shared
Hugging Face cache after the job completes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from datasets import load_dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/zoomai/video/yin.zhu/datasets/emilia",
        help="Directory used for the dataset and Hugging Face caches.",
    )
    return parser.parse_args()


def _cache_heartbeat(root: Path, stop: threading.Event) -> None:
    while not stop.wait(60):
        try:
            result = subprocess.run(
                ["du", "-sh", str(root)],
                check=True,
                capture_output=True,
                text=True,
            )
            cache_size = result.stdout.split()[0]
        except (OSError, subprocess.CalledProcessError, IndexError):
            cache_size = "unknown"
        free_tb = shutil.disk_usage(root).free / (1024**4)
        print(
            f"emilia_download_heartbeat cache_size={cache_size} "
            f"free_tb={free_tb:.2f} unix={time.time():.0f}",
            flush=True,
        )


def main() -> None:
    args = _parse_args()
    root = Path(args.root)
    cache_home = root / "hf_home"
    dataset_cache = cache_home / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    dataset_cache.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_home))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_home / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(dataset_cache))

    for split, pattern in (("en", "Emilia/EN/*.tar"), ("zh", "Emilia/ZH/*.tar")):
        free_tb = shutil.disk_usage(root).free / (1024**4)
        print(
            f"emilia_download_start split={split} pattern={pattern} "
            f"free_tb={free_tb:.2f}",
            flush=True,
        )
        heartbeat_stop = threading.Event()
        heartbeat = threading.Thread(
            target=_cache_heartbeat,
            args=(root, heartbeat_stop),
            daemon=True,
        )
        heartbeat.start()
        try:
            dataset = load_dataset(
                "amphion/Emilia-Dataset",
                data_files={split: pattern},
                split=split,
                streaming=False,
                cache_dir=os.environ["HF_DATASETS_CACHE"],
            )
        finally:
            heartbeat_stop.set()
            heartbeat.join(timeout=2)
        print(
            f"emilia_download_complete split={split} rows={len(dataset)}",
            flush=True,
        )

    print("emilia_download_all_complete", flush=True)


if __name__ == "__main__":
    main()
