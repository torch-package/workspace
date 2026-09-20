from __future__ import annotations

import torch

from scripts.unist.diagnose_pre_vq_id_gate import _frame_locator, _mismatch_count


def test_frame_locator_preserves_utterance_offsets() -> None:
    records = [
        {
            "source_index": 10,
            "sample_id": "a",
            "ids": torch.zeros(2, dtype=torch.long),
        },
        {
            "source_index": 11,
            "sample_id": "b",
            "ids": torch.zeros(3, dtype=torch.long),
        },
    ]

    locator = _frame_locator(records, start=10)

    assert locator == [
        (10, "a", 0),
        (10, "a", 1),
        (11, "b", 0),
        (11, "b", 1),
        (11, "b", 2),
    ]
    assert _mismatch_count(torch.tensor([1, 2, 2]), torch.tensor([1, 3, 2])) == 1
