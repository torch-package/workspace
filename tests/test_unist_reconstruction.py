from __future__ import annotations

from argparse import Namespace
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

from scripts.unist.bicodec_reconstruction import _produce_options
from zhuyin.datasets.unist import UniST
from zhuyin.datasets.unist_reconstruction import (
    UniSTBicodecWaveformProvider,
    _bicodec_codes,
)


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
    class codec:
        config = {"latent_hop_length": 6}

    def __init__(self) -> None:
        self.calls: list[dict[str, torch.Tensor]] = []

    def detokenize(self, codes: dict[str, torch.Tensor]) -> torch.Tensor:
        self.calls.append(codes)
        return torch.ones((1, 1, 12), dtype=torch.float32)


class _BatchDetokenizer:
    class codec:
        config = {"latent_hop_length": 4}

    def __init__(self) -> None:
        self.calls: list[dict[str, torch.Tensor]] = []

    def detokenize(self, codes: dict[str, torch.Tensor]) -> torch.Tensor:
        self.calls.append(codes)
        return torch.ones((codes["semantic"].shape[0], 1, 12), dtype=torch.float32)


def test_bicodec_codes_drop_codebook_column() -> None:
    audio = cast(AudioItem, _sample()[Role.SOURCE, Modality.AUDIO])
    codes = _bicodec_codes(audio)

    assert torch.equal(codes["semantic"], torch.tensor([[1, 2]]))
    assert torch.equal(codes["global"], torch.tensor([[3, 4]]))


def test_waveform_provider_decodes_both_roles() -> None:
    detokenizer = _Detokenizer()
    provider = UniSTBicodecWaveformProvider("cpu", _detokenizer=detokenizer)

    output = provider(_sample())
    assert len(detokenizer.calls) == 2
    for role in (Role.SOURCE, Role.TARGET):
        audio = cast(AudioItem, output[role, Modality.AUDIO])
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        assert sample_rate == 16_000
        assert waveform.shape == (1, 12)
        assert waveform.device.type == "cpu"


def test_waveform_provider_decodes_a_padded_batch_and_crops() -> None:
    detokenizer = _BatchDetokenizer()
    provider = UniSTBicodecWaveformProvider("cpu", _detokenizer=detokenizer)

    output = provider.call_batch((_sample(), _sample()))

    assert len(detokenizer.calls) == 2
    assert detokenizer.calls[0]["semantic"].shape == (2, 2)
    assert detokenizer.calls[1]["semantic"].shape == (2, 3)
    source = cast(AudioItem, output[0][Role.SOURCE, Modality.AUDIO])
    target = cast(AudioItem, output[0][Role.TARGET, Modality.AUDIO])
    assert source.views[AudioView.WAVEFORM][0].shape == (1, 8)
    assert target.views[AudioView.WAVEFORM][0].shape == (1, 12)


def test_unist_reconstruction_composes_independent_token_view(tmp_path: Any) -> None:
    waveform = UniST(split="train").decode_bicodec(root=tmp_path / "waveform")
    glm4 = waveform.tokenize("glm4", root=tmp_path / "glm4")

    assert waveform.output_dir == tmp_path / "waveform"
    assert glm4.input_id == waveform.input_id
    assert glm4.source is waveform


def test_unist_reconstruction_composes_pre_vq_resource(tmp_path: Any) -> None:
    waveform = UniST(split="train").decode_bicodec(root=tmp_path / "waveform")
    targets = waveform.pre_vq(root=tmp_path / "pre-vq", feature_dtype="float32")

    assert targets.waveform is waveform
    assert targets.output_dir == tmp_path / "pre-vq"
    assert targets.feature_dtype == "float32"


def test_glm4_producer_options_are_explicit() -> None:
    class Args:
        device = "cuda:0"
        max_new_samples = None
        max_shard_samples = 100
        batch_size = 32
        commit_samples = 16
        num_workers = 8
        prefetch_factor = 2
        write_workers = 1
        write_prefetch = 2

    args = cast("Namespace", Args())
    assert _produce_options(args)["batch_size"] == 32
    assert _produce_options(args)["num_workers"] == 8
