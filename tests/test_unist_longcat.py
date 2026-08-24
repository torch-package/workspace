from __future__ import annotations

from typing import Any, cast

import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.unist.longcat import UniSTLongCatProvider, _bicodec_codes


def _sample() -> dict[tuple[Role, Modality], Any]:
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.tensor([[1], [2]], dtype=torch.long),
                    "global": torch.tensor([[3], [4]], dtype=torch.long),
                }
            }
        ),
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: "hello"},
            meta={TextMeta.LANG: Lang.EN},
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.tensor([[5], [6], [7]], dtype=torch.long),
                    "global": torch.tensor([[8], [9]], dtype=torch.long),
                }
            }
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: "你好"},
            meta={TextMeta.LANG: Lang.ZH},
        ),
    }


class _Detokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, torch.Tensor]] = []

    def detokenize(self, codes: dict[str, torch.Tensor]) -> torch.Tensor:
        self.calls.append(codes)
        return torch.zeros((1, 1, 32), dtype=torch.float32)


class _Tokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[AudioView, Any]] = []

    def __call__(self, views: dict[AudioView, Any]) -> dict[str, torch.Tensor]:
        self.calls.append(views)
        return {
            "semantic": torch.tensor([[10], [11]], dtype=torch.long),
            "acoustic": torch.tensor([[20, 21, 22], [23, 24, 25]], dtype=torch.long),
        }


def test_bicodec_codes_drop_canonical_codebook_column() -> None:
    audio = _sample()[Role.SOURCE, Modality.AUDIO]

    codes = _bicodec_codes(audio)
    assert torch.equal(codes["semantic"], torch.tensor([[1, 2]], dtype=torch.long))
    assert torch.equal(codes["global"], torch.tensor([[3, 4]], dtype=torch.long))


def test_provider_decodes_both_roles_and_returns_longcat_items() -> None:
    detokenizer = _Detokenizer()
    tokenizer = _Tokenizer()
    output = UniSTLongCatProvider(
        "cuda:0",
        _detokenizer=detokenizer,
        _tokenizer=tokenizer,
    )(_sample())

    assert len(detokenizer.calls) == 2
    assert len(tokenizer.calls) == 2
    for role in (Role.SOURCE, Role.TARGET):
        item = cast(AudioItem, output[role, Modality.AUDIO])
        codes = cast(dict[str, torch.Tensor], item.tokenizer_codes(AudioView.LONGCAT))
        assert torch.equal(
            codes["semantic"], torch.tensor([[10], [11]], dtype=torch.long)
        )
        assert torch.equal(
            codes["acoustic"],
            torch.tensor([[20, 21, 22], [23, 24, 25]], dtype=torch.long),
        )
