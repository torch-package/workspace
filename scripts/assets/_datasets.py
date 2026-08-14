"""Dataset, speaker-grid, and tokenizer adapters for the asset observer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Protocol, cast

from zhuyin.tokenizers.audio_bpe import Artifact

from ._catalog import (
    AssetBrowser,
    AssetProbe,
    Selection,
    _inspect_dataset,
    _path_info,
    opened,
)
from ._preview import (
    _audio_media,
    _axis_summary,
    _bounded_values,
    _choice_selector,
    _decode_audio_payload,
    _enum_value,
    _integer_selector,
    _preview_fields,
    _selected_integer,
    _waveform_pair,
)

_COMMON_VOICE_SPLITS = ("train", "dev", "test", "validated", "invalidated", "other")
_WMT19_SPLITS = ("train[:64]", "train", "validation", "test")


class _MapAsset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> object: ...


class _DatasetSpec(Protocol):
    id: str
    source: object
    path: str
    split: str | None
    version: str | None
    load_options: Mapping[str, object]


class _SpecAsset(_MapAsset, Protocol):
    spec: _DatasetSpec


class _GridSelection(Protocol):
    def load(self, *, view: object | None = None) -> object: ...


class _SpeakerGridRow(Protocol):
    source_index: int
    role: object


class _SpeakerGridAsset(Protocol):
    shape: Sequence[int]
    source_indices: Sequence[int]
    speaker_ids: Sequence[str]
    text_roles: Sequence[object]
    row_specs: Sequence[_SpeakerGridRow]
    audio_ref: tuple[object, object]
    cells: _MapAsset

    def __len__(self) -> int: ...

    def select(
        self,
        *,
        source: int,
        text: object,
        speaker: str,
    ) -> _GridSelection: ...


class _CodecBPEAsset(Protocol):
    vocab_size: int
    codebook_sizes: Sequence[int]


def _resolve_common_voice(split: str) -> dict[str, object]:
    from zhuyin.datasets.common_voice import dataset_root

    return {
        "kind": "dataset",
        "split": split,
        **_path_info(dataset_root()),
    }


def _load_common_voice(split: str) -> object:
    from zhuyin.datasets.common_voice import CommonVoice

    return CommonVoice(split=split).load()


def _inspect_common_voice(dataset: object) -> dict[str, object]:
    result = _inspect_dataset(dataset)
    spec = cast(_SpecAsset, dataset).spec
    languages = cast(Sequence[str], spec.load_options.get("subdirs", ()))
    result["spec"] = {
        "source": _enum_value(spec.source),
        "path": str(spec.path),
        "split": spec.split,
        "version": spec.version,
        "languages": list(languages),
    }
    return result


def _describe_common_voice(selection: Selection) -> dict[str, object]:
    with opened(cast(_SpecAsset, _load_common_voice("train"))) as head:
        corpus_root = Path(head.spec.path)
    languages = tuple(
        sorted(
            path.name
            for path in corpus_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
    )
    splits = _COMMON_VOICE_SPLITS
    language = selection.get("language")
    if language in languages:
        root = corpus_root / language
        available = tuple(split for split in splits if (root / f"{split}.tsv").is_file())
        if available:
            splits = available
    return {
        "kind": "audio",
        "selectors": [
            _choice_selector("language", "Language", languages),
            _choice_selector("split", "Split", splits),
            _integer_selector("sample_index", "Sample", minimum=0),
        ],
    }


def _preview_common_voice(selection: Selection) -> dict[str, object]:
    from anydataset.types import AudioItem, AudioView, Modality, Role

    language = selection["language"]
    split = selection["split"]
    sample_index = _selected_integer(selection["sample_index"], "sample_index")
    with opened(cast(_SpecAsset, _load_common_voice("train"))) as head:
        corpus_root = Path(head.spec.path)
    dataset = _load_common_voice_language(corpus_root, language=language, split=split)
    with opened(dataset):
        sample_count = len(dataset)
        if sample_index >= sample_count:
            raise IndexError(
                f"sample index {sample_index} is out of range for {sample_count} samples."
            )
        sample = cast(Mapping[object, object], dataset[sample_index])
        audio_ref = (Role.DEFAULT, Modality.AUDIO)
        audio = sample.get(audio_ref)
        if not isinstance(audio, AudioItem):
            raise TypeError("Common Voice sample must contain default audio.")
        if AudioView.FILE not in audio.views:
            raise ValueError("Common Voice default audio must contain AudioView.FILE.")
        waveform, sample_rate = _decode_audio_payload(audio.views[AudioView.FILE])
        return {
            "kind": "audio",
            "metadata": {
                "language": language,
                "split": split,
                "sample_index": sample_index,
                "sample_count": sample_count,
            },
            "fields": _preview_fields(
                sample,
                excluded={"default.audio.views.file"},
            ),
            "media": _audio_media(waveform, sample_rate),
        }


def _load_common_voice_language(corpus_root: Path, *, language: str, split: str) -> _MapAsset:
    from zhuyin.datasets.common_voice import CommonVoice

    return cast(
        _MapAsset,
        CommonVoice(root=corpus_root, language=language, split=split).load(),
    )


def _resolve_wmt19(split: str) -> dict[str, object]:
    from anydataset import anydataset_home

    from zhuyin.datasets.wmt19 import WMT19

    spec = WMT19(split=split).spec
    cache_path = anydataset_home() / "cache" / "sources" / spec.id
    return {
        "kind": "dataset",
        "split": split,
        "source_path": spec.path,
        "spec_id": spec.id,
        **_path_info(cache_path),
    }


def _load_wmt19(split: str) -> object:
    from zhuyin.datasets.wmt19 import WMT19

    return WMT19(split=split).load()


def _inspect_wmt19(dataset: object) -> dict[str, object]:
    result = _inspect_dataset(dataset)
    spec = cast(_SpecAsset, dataset).spec
    result["spec"] = {
        "source": _enum_value(spec.source),
        "path": str(spec.path),
        "split": spec.split,
        "version": spec.version,
        "load_options": dict(spec.load_options),
    }
    return result


def _describe_wmt19(selection: Selection) -> dict[str, object]:
    selected = selection.get("split")
    splits = _WMT19_SPLITS
    if selected is not None and selected not in splits:
        splits = (selected, *splits)
    return {
        "kind": "structure",
        "selectors": [
            _choice_selector("split", "Split", splits),
            _integer_selector("sample_index", "Sample", minimum=0),
        ],
    }


def _preview_wmt19(selection: Selection) -> dict[str, object]:
    split = selection["split"]
    sample_index = _selected_integer(selection["sample_index"], "sample_index")
    dataset = cast(_MapAsset, _load_wmt19(split))
    with opened(dataset):
        sample_count = len(dataset)
        if sample_index >= sample_count:
            raise IndexError(
                f"sample index {sample_index} is out of range for {sample_count} samples."
            )
        return {
            "kind": "structure",
            "metadata": {
                "split": split,
                "sample_index": sample_index,
                "sample_count": sample_count,
            },
            "fields": _preview_fields(dataset[sample_index]),
        }


def _qwen_probe(tokenizer: str | None) -> AssetProbe:
    entry = "zhuyin.datasets.wmt19.qwen_speaker_grid"
    if tokenizer is not None:
        entry = f"{entry}(tokenizer={tokenizer!r})"
    return AssetProbe(
        entry=entry,
        resolve=partial(_resolve_qwen, tokenizer=tokenizer),
        load=partial(_load_qwen, tokenizer=tokenizer),
        inspect=_inspect_qwen,
        sample=partial(_sample_qwen, tokenizer=tokenizer),
        browser=AssetBrowser(
            describe=partial(_describe_qwen, tokenizer=tokenizer),
            preview=partial(_preview_qwen, tokenizer=tokenizer),
        ),
    )


def _resolve_qwen(split: str, *, tokenizer: str | None) -> dict[str, object]:
    from zhuyin.datasets.wmt19._qwen_tts_resource import (
        speaker_grid_manifest_path,
        speaker_grid_resource,
        speaker_grid_root,
        speaker_grid_summary_manifest_path,
    )

    root = speaker_grid_root(tokenizer=tokenizer)
    resource = speaker_grid_resource(tokenizer=tokenizer)
    return {
        "kind": "speaker_grid",
        "split": split,
        "view": resource.name,
        "manifest_path": str(speaker_grid_manifest_path(root)),
        "summary_manifest_path": str(speaker_grid_summary_manifest_path(root)),
        **_path_info(root),
    }


def _load_qwen(split: str, *, tokenizer: str | None) -> object:
    from zhuyin.datasets.wmt19 import qwen_speaker_grid

    return qwen_speaker_grid(tokenizer=tokenizer, split=split).load()


def _inspect_qwen(grid: object) -> dict[str, object]:
    resolved = cast(_SpeakerGridAsset, grid)
    shape = tuple(resolved.shape)
    source_indices = tuple(resolved.source_indices)
    speaker_ids = tuple(resolved.speaker_ids)
    text_roles = tuple(resolved.text_roles)
    return {
        "shape": list(shape),
        "sample_count": len(resolved),
        "cell_count": len(resolved.cells),
        "source_indices": _axis_summary(source_indices),
        "text_roles": [_enum_value(value) for value in text_roles],
        "speaker_ids": _bounded_values(speaker_ids),
        "empty": any(size == 0 for size in shape),
    }


def _sample_qwen(grid: object, sample_index: int, *, tokenizer: str | None) -> object:
    from anydataset.types import AudioView

    resolved = cast(_SpeakerGridAsset, grid)
    source_indices = tuple(resolved.source_indices)
    if sample_index >= len(source_indices):
        raise IndexError(
            f"sample index {sample_index} is out of range for {len(source_indices)} sources."
        )
    expected_view = AudioView.WAVEFORM if tokenizer is None else AudioView(tokenizer)
    return resolved.select(
        source=source_indices[sample_index],
        text=resolved.text_roles[0],
        speaker=resolved.speaker_ids[0],
    ).load(view=expected_view)


def _describe_qwen(selection: Selection, *, tokenizer: str | None) -> dict[str, object]:
    split = selection.get("split", "train")
    if split != "train":
        split = "train"
    grid = cast(_SpeakerGridAsset, _load_qwen(split, tokenizer=tokenizer))
    with opened(grid):
        source_indices = tuple(grid.source_indices)
        source = _integer_selector("source_index", "Source", minimum=0)
        if source_indices:
            source["minimum"] = min(source_indices)
            source["maximum"] = max(source_indices)
        return {
            "kind": "audio" if tokenizer is None else "structure",
            "selectors": [
                _choice_selector("split", "Split", ("train",)),
                source,
                _choice_selector("text_role", "Text", tuple(grid.text_roles)),
                _choice_selector("speaker_id", "Speaker", tuple(grid.speaker_ids)),
            ],
        }


def _preview_qwen(selection: Selection, *, tokenizer: str | None) -> dict[str, object]:
    from anydataset.types import AudioItem, AudioView

    split = selection["split"]
    source_index = _selected_integer(selection["source_index"], "source_index")
    text_role = selection["text_role"]
    speaker_id = selection["speaker_id"]
    grid = cast(_SpeakerGridAsset, _load_qwen(split, tokenizer=tokenizer))
    with opened(grid):
        row_index = next(
            (
                index
                for index, row in enumerate(grid.row_specs)
                if row.source_index == source_index and str(_enum_value(row.role)) == text_role
            ),
            None,
        )
        if row_index is None:
            raise ValueError(
                f"Qwen TTS grid has no row for source {source_index} and text {text_role!r}."
            )
        try:
            speaker_index = tuple(grid.speaker_ids).index(speaker_id)
        except ValueError as error:
            raise ValueError(f"Qwen TTS grid has no speaker {speaker_id!r}.") from error
        flat_index = row_index * len(grid.speaker_ids) + speaker_index
        sample = cast(Mapping[object, object], grid.cells[flat_index])
        audio = sample.get(grid.audio_ref)
        if not isinstance(audio, AudioItem):
            raise TypeError(f"Qwen TTS sample must contain audio at {grid.audio_ref!r}.")

        expected = AudioView.WAVEFORM if tokenizer is None else AudioView(tokenizer)
        if expected not in audio.views:
            raise ValueError(f"Qwen TTS sample does not contain AudioView.{expected.name}.")
        metadata = {
            "split": split,
            "source_index": source_index,
            "text_role": text_role,
            "speaker_id": speaker_id,
            "flat_index": flat_index,
        }
        fields = _preview_fields(sample)
        if tokenizer is None:
            waveform, sample_rate = _waveform_pair(audio.views[AudioView.WAVEFORM])
            return {
                "kind": "audio",
                "metadata": metadata,
                "fields": fields,
                "media": _audio_media(waveform, sample_rate),
            }
        return {
            "kind": "structure",
            "metadata": metadata,
            "fields": fields,
        }


def _codec_bpe_probe(artifact: Artifact) -> AssetProbe:
    return AssetProbe(
        entry="zhuyin.tokenizers.audio_bpe.Artifact(...).load()",
        resolve=partial(_resolve_codec_bpe, artifact=artifact),
        load=partial(_load_codec_bpe, artifact=artifact),
        inspect=_inspect_codec_bpe,
        sample=None,
    )


def _resolve_codec_bpe(split: str, *, artifact: Artifact) -> dict[str, object]:
    del split
    path = artifact.path()
    state = path / "codec_bpe.json"
    result: dict[str, object] = {
        "kind": "tokenizer",
        "parameters": {
            "vocab_size": artifact.requested_vocab_size,
            "min_frequency": artifact.min_frequency,
            "max_token_length": artifact.max_token_length,
            "codebook_sizes": list(artifact.codebook_sizes),
            "sample_limit": artifact.sample_limit,
        },
        "artifact_file": str(state),
        **_path_info(path),
    }
    if state.is_file():
        result["artifact_bytes"] = state.stat().st_size
    return result


def _load_codec_bpe(split: str, *, artifact: Artifact) -> object:
    del split
    return artifact.load()


def _inspect_codec_bpe(tokenizer: object) -> dict[str, object]:
    resolved = cast(_CodecBPEAsset, tokenizer)
    return {
        "vocab_size": resolved.vocab_size,
        "codebook_sizes": list(resolved.codebook_sizes),
    }
