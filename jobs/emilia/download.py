#!/usr/bin/env python3
"""Download selected Emilia-Dataset English and Chinese dataset shards.

The ``--edition`` switch keeps the original Emilia and Emilia-YODAS namespaces
separate while reusing the same non-streaming materialization workflow.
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
    parser.add_argument(
        "--edition",
        choices=("emilia", "yodas"),
        default="emilia",
        help="Dataset namespace to materialize (default: emilia).",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=("en", "zh"),
        default=("en", "zh"),
        help="Languages to download (default: en zh).",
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

    edition_root = "Emilia" if args.edition == "emilia" else "Emilia-YODAS"
    for split in args.languages:
        pattern = f"{edition_root}/{split.upper()}/*.tar"
        free_tb = shutil.disk_usage(root).free / (1024**4)
        print(
            f"emilia_download_start edition={args.edition} split={split} "
            f"pattern={pattern} "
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
            f"emilia_download_complete edition={args.edition} "
            f"split={split} rows={len(dataset)}",
            flush=True,
        )

    print(f"emilia_download_all_complete edition={args.edition}", flush=True)


if __name__ == "__main__":
    main()
