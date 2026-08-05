from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from anydataset.dataset import IndexSelection, MapStyleABC
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from scripts.qwen_tts import wmt19_speaker_grid as script
from zhuyin.datasets.qwen_tts_grid import (
    SPEAKER_GRID_DATASETS_HOME_ENV,
    speaker_grid_manifest_path,
    speaker_grid_summary_manifest_path,
)


def _sample(source: str, target: str):
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


def test_speaker_grid_task_orders_roles_then_speakers() -> None:
    roles = (Role.SOURCE, Role.TARGET)
    speakers = ("vivian", "ryan")

    tasks = [
        script.speaker_grid_task(index, roles=roles, speaker_ids=speakers)
        for index in range(8)
    ]

    assert [(task.source_index, task.role, task.speaker_id) for task in tasks] == [
        (0, Role.SOURCE, "vivian"),
        (0, Role.SOURCE, "ryan"),
        (0, Role.TARGET, "vivian"),
        (0, Role.TARGET, "ryan"),
        (1, Role.SOURCE, "vivian"),
        (1, Role.SOURCE, "ryan"),
        (1, Role.TARGET, "vivian"),
        (1, Role.TARGET, "ryan"),
    ]


def test_speaker_grid_dataset_projects_offset_role_and_speaker() -> None:
    dataset = [_sample("s0", "t0"), _sample("s1", "t1"), _sample("s2", "t2")]
    view = script.SpeakerGridDataset(
        cast(MapStyleABC, dataset),
        offset=1,
        limit=2,
        roles=(Role.SOURCE, Role.TARGET),
        speaker_ids=("vivian", "ryan"),
    )

    assert len(view) == 8
    first = cast(TextItem, view[0][Role.DEFAULT, Modality.TEXT])
    third = cast(TextItem, view[2][Role.DEFAULT, Modality.TEXT])
    last = cast(TextItem, view[7][Role.DEFAULT, Modality.TEXT])

    assert first.views[TextView.TEXT] == "s1"
    assert first.views[TextView.SPEAKERS] == "vivian"
    assert first.meta[TextMeta.SOURCE_INDEX] == 1
    assert first.meta[TextMeta.LANG] is Lang.ZH
    assert third.views[TextView.TEXT] == "t1"
    assert third.views[TextView.SPEAKERS] == "vivian"
    assert third.meta[TextMeta.LANG] is Lang.EN
    assert last.views[TextView.TEXT] == "t2"
    assert last.views[TextView.SPEAKERS] == "ryan"
    assert last.meta[TextMeta.SOURCE_INDEX] == 2
    assert last.meta[TextMeta.LANG] is Lang.EN


def test_speaker_grid_dataset_and_manifest_use_sparse_global_indices(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class BaseDataset(MapStyleABC):
        def __init__(self) -> None:
            self.samples = tuple(_sample(f"s{index}", f"t{index}") for index in range(30))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int):
            return self.samples[index]

    dataset = IndexSelection(BaseDataset(), (3, 11, 29))
    view = script.SpeakerGridDataset(
        dataset,
        offset=1,
        limit=2,
        roles=(Role.SOURCE,),
        speaker_ids=("vivian",),
    )
    first = cast(TextItem, view[0][Role.DEFAULT, Modality.TEXT])
    last = cast(TextItem, view[1][Role.DEFAULT, Modality.TEXT])
    assert first.meta[TextMeta.SOURCE_INDEX] == 11
    assert last.meta[TextMeta.SOURCE_INDEX] == 29

    args = script.parse_args(
        [
            "--root",
            str(tmp_path / "wmt19"),
            "--output-dir",
            str(tmp_path / "out"),
            "--offset",
            "1",
            "--limit",
            "2",
            "--role",
            "source",
            "--speaker-id",
            "vivian",
        ]
    )
    config = script.config_from_args(args)
    monkeypatch.setattr(
        script,
        "StoreFactory",
        lambda _root, _split, **_kwargs: lambda: dataset,
    )

    script.write_manifest(config)

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert [entry["source_index"] for entry in manifest["entries"]] == [11, 29]


def test_write_manifest_uses_available_source_count(tmp_path: Path, monkeypatch) -> None:
    args = script.parse_args([
        "--root",
        str(tmp_path / "wmt19"),
        "--output-dir",
        str(tmp_path / "out"),
        "--offset",
        "1",
        "--limit",
        "10",
    ])
    config = script.config_from_args(args)
    monkeypatch.setattr(
        script,
        "StoreFactory",
        lambda _root, _split, **_kwargs: lambda: [
            _sample("s0", "t0"),
            _sample("s1", "t1"),
            _sample("s2", "t2"),
        ],
    )

    script.write_manifest(config)

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    lines = config.manifest_jsonl_path.read_text(encoding="utf-8").splitlines()
    assert manifest["source_count"] == 2
    assert manifest["source_filter"] == "speech_translation_v1"
    assert manifest["flat_sample_count"] == 8
    assert len(manifest["entries"]) == 8
    assert len(lines) == 8
    assert manifest["entries"][0] == {
        "flat_index": 0,
        "role": "source",
        "source_index": 1,
        "speaker_id": "vivian",
    }


def test_write_speaker_grid_store_materializes_flat_grid_and_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "wmt19"
    output_dir = tmp_path / "out"
    datasets = [[_sample("s0", "t0"), _sample("s1", "t1")]]
    materializer_calls = []
    write_calls = []

    class FakeMaterializer:
        def __init__(self, output: Path, **kwargs: object) -> None:
            materializer_calls.append({"output": output, "kwargs": kwargs})

        def write(self, **kwargs: object) -> None:
            write_calls.append(kwargs)
            dataset_factory = kwargs["dataset_factory"]
            dataset = dataset_factory()
            first = cast(TextItem, dataset[0][Role.DEFAULT, Modality.TEXT])
            assert len(dataset) == 1
            assert first.views[TextView.TEXT] == "s1"
            assert first.views[TextView.SPEAKERS] == "vivian"
            assert first.meta[TextMeta.SOURCE_INDEX] == 1

    def store_factory(root_arg: Path | None, split: str, **kwargs: object):
        assert root_arg == root
        assert split == "dev"
        assert kwargs == {"text_only": True, "filter": "speech_translation_v1"}
        return lambda: datasets[0]

    monkeypatch.setattr(script, "is_ready_store", lambda _path: False)
    monkeypatch.setattr(script, "store_sample_count", lambda _path: 1)
    monkeypatch.setattr(script, "StoreFactory", store_factory)
    monkeypatch.setattr(script, "ModalityMaterializer", FakeMaterializer)
    args = script.parse_args(
        [
            "--root",
            str(root),
            "--output-dir",
            str(output_dir),
            "--split",
            "dev",
            "--offset",
            "1",
            "--limit",
            "1",
            "--role",
            "source",
            "--speaker-id",
            "vivian",
            "--model",
            "qwen-test",
            "--audio-format",
            "opus",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--write-workers",
            "0",
            "--device",
            "cpu",
            "--top-k",
            "20",
            "--attn-implementation",
            "flash_attention_2",
        ]
    )
    config = script.config_from_args(args)

    stage = script.write_speaker_grid_store(config)

    assert stage["name"] == "qwen_tts_speaker_grid"
    assert stage["path"] == str(output_dir)
    assert stage["reused"] is False
    assert stage["sample_count"] == 1
    assert materializer_calls[0]["output"] == output_dir
    assert materializer_calls[0]["kwargs"]["split"] == "dev"
    assert materializer_calls[0]["kwargs"]["batch_size"] == 2
    assert materializer_calls[0]["kwargs"]["num_workers"] == 0
    assert materializer_calls[0]["kwargs"]["prefetch_factor"] is None
    assert materializer_calls[0]["kwargs"]["write_workers"] == 0
    assert materializer_calls[0]["kwargs"]["write_prefetch"] is None
    assert materializer_calls[0]["kwargs"]["input_id"] == (
        "wmt19-qwen-speaker-grid-dev-speech_translation_v1-1-1-source-vivian"
    )
    assert materializer_calls[0]["kwargs"]["provider_id"] == "qwen-tts-speaker-grid-opus"
    provider_factory = write_calls[0]["provider_factory"]
    assert provider_factory.model == "qwen-test"
    assert provider_factory.audio_format == "opus"
    assert provider_factory.runtime_kwargs == {"top_k": 20}
    assert str(provider_factory.load_options["dtype"]) == "torch.bfloat16"
    assert provider_factory.load_options["attn_implementation"] == "flash_attention_2"
    assert write_calls[0]["devices"] == ("cpu",)

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    lines = [
        json.loads(line)
        for line in config.manifest_jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert manifest["flat_sample_count"] == 1
    assert manifest["entries"] == [
        {
            "flat_index": 0,
            "role": "source",
            "source_index": 1,
            "speaker_id": "vivian",
        }
    ]
    assert lines == manifest["entries"]


def test_parse_args_defaults_to_two_roles_and_two_speakers(tmp_path: Path) -> None:
    args = script.parse_args([
        "--output-dir",
        str(tmp_path / "out"),
    ])

    assert args.roles == (Role.SOURCE, Role.TARGET)
    assert args.speaker_id == ["vivian", "ryan"]
    assert args.source_filter == "speech_translation_v1"
    assert args.limit == 10_000
    assert args.audio_format == "opus"
    assert args.opus_compression_level == 0.8
    assert args.batch_size == 32
    assert args.num_workers == 4
    assert args.prefetch_factor == 2
    assert args.write_workers == 2
    assert args.write_prefetch == 4
    assert args.dtype == "bfloat16"


def test_parse_args_defaults_output_dir_from_resource_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(SPEAKER_GRID_DATASETS_HOME_ENV, str(tmp_path / "datasets"))
    args = script.parse_args(
        [
            "--root",
            str(tmp_path / "wmt19"),
            "--offset",
            "2",
            "--limit",
            "3",
        ]
    )
    config = script.config_from_args(args)

    expected = (
        tmp_path / "datasets" / "wmt19_qwen_tts_speaker_grid" / "train_2_3"
    )
    assert args.output_dir is None
    assert config.output_dir == expected
    assert config.manifest_path == speaker_grid_summary_manifest_path(expected)
    assert config.manifest_jsonl_path == speaker_grid_manifest_path(expected)


def test_parse_args_can_select_raw_source(tmp_path: Path) -> None:
    args = script.parse_args([
        "--output-dir",
        str(tmp_path / "out"),
        "--raw-source",
    ])

    assert args.source_filter is None


def test_load_options_maps_dtype_to_qwen_loader_dtype(tmp_path: Path) -> None:
    args = script.parse_args([
        "--root",
        str(tmp_path / "wmt19"),
        "--output-dir",
        str(tmp_path / "out"),
        "--dtype",
        "bfloat16",
        "--attn-implementation",
        "flash_attention_2",
    ])

    options = script.load_options(script.config_from_args(args))

    assert "torch_dtype" not in options
    assert str(options["dtype"]) == "torch.bfloat16"
    assert options["attn_implementation"] == "flash_attention_2"
