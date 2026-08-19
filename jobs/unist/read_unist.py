from __future__ import annotations

import argparse

import torch

from zhuyin.datasets.unist import UniST


def main() -> None:
    parser = argparse.ArgumentParser(description="Read and cache one UniST split.")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    dataset = UniST(split=args.split).load()
    print("DATASET_SPEC", dataset.spec, flush=True)
    print("DATASET_LEN", len(dataset), flush=True)
    sample = dataset[0]
    print(
        "SAMPLE_KEYS",
        [(key[0].value, key[1].value) for key in sample],
        flush=True,
    )
    for key, item in sample.items():
        print(
            "FIELD",
            key,
            type(item).__name__,
            list(item.views.keys()),
            dict(item.meta),
            flush=True,
        )
        for view, value in item.views.items():
            if torch.is_tensor(value):
                print(
                    "VIEW", key, view, list(value.shape), str(value.dtype), flush=True
                )
            elif isinstance(value, dict):
                print(
                    "VIEW_MAP",
                    key,
                    view,
                    {
                        name: (list(entry.shape), str(entry.dtype))
                        if torch.is_tensor(entry)
                        else type(entry).__name__
                        for name, entry in value.items()
                    },
                    flush=True,
                )
            else:
                print("VIEW_VALUE", key, view, type(value).__name__, flush=True)


if __name__ == "__main__":
    main()
