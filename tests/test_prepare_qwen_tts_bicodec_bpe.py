from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import overload

import pytest
import torch
from anydataset.store import DatasetWriter
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)
from anytrain.audio.bpe import CodecBPETrainerSpec

from scripts.wmt19.qwen_tts import bpe as script
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19._qwen_tts_resource import speaker_grid_manifest_path


class FakeDataset(Sequence[Sample]):
    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    @overload
    def __getitem__(self, index: int) -> Sample: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[Sample]: ...

    def __getitem__(self, index: int | slice) -> Sample | Sequence[Sample]:
        return self.samples[index]


def test_corpus_reads_only_structured_semantic_stream() -> None:
    dataset = FakeDataset(
        [
            sample(
                semantic=[1, 2, 1, 2],
                global_codes=[[50, 60], [70, 80]],
            )
        ]
    )

    assert list(script.corpus(dataset)) == [[[1], [2], [1], [2]]]


def test_corpus_rejects_legacy_acoustic_field() -> None:
    sample_value = sample(semantic=[1, 2], global_codes=[[3, 4]])
    audio = sample_value[Role.DEFAULT, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    legacy = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": audio.views[AudioView.BICODEC]["semantic"],
                    "acoustic": audio.views[AudioView.BICODEC]["global"],
                }
            }
        )
    }

    with pytest.raises(ValueError, match="bicodec_global"):
        script.semantic_frames_for(legacy)


def test_source_contract_binds_grid_provenance_manifest_and_cell_prefix(
    tmp_path: Path,
) -> None:
    root = tmp_path / "bicodec-grid"
    DatasetWriter(
        root,
        dataset_id="qwen-grid",
        split="train",
        provenance={
            "input_id": "qwen-grid-input-v1",
            "provider_id": audio_tokenizer_binding("bicodec").provider_id,
            "output_id": "view-v1:qwen-grid",
        },
    ).write([_grid_sample()])
    speaker_grid_manifest_path(root).write_text(
        json.dumps(
            {
                "flat_index": 0,
                "source_index": 7,
                "role": Role.SOURCE.value,
                "speaker_id": "vivian",
                "sample_id": "wmt19-source-7",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    source = script.source_contract(root, split="train", cell_limit=1)

    assert source["input_id"] == "qwen-grid-input-v1"
    assert source["provider_id"] == audio_tokenizer_binding("bicodec").provider_id
    assert source["cell_count"] == 1
    assert source["selected_cell_count"] == 1
    assert str(source["manifest_digest"]).startswith("sha256:")
    assert str(source["cell_prefix_digest"]).startswith("sha256:")


def test_run_trains_with_frozen_trainer_and_publishes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = FakeDataset(
        [sample(semantic=[1, 2, 1, 2], global_codes=[[3, 4]])]
    )
    closed = False
    train_calls: list[dict[str, object]] = []

    class FakeGrid:
        cells = dataset
        sealed = True

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            nonlocal closed
            closed = True

    class FakeView:
        @staticmethod
        def load() -> FakeGrid:
            return FakeGrid()

    class FakeBPE:
        codebook_sizes = (8192,)
        vocab_size = 3

        @classmethod
        def train_from_spec(cls, corpus, **kwargs: object):
            train_calls.append(kwargs)
            assert list(corpus()) == [[[1], [2], [1], [2]]]
            return cls()

        @classmethod
        def from_pretrained(cls, _path: Path):
            return cls()

        def save_pretrained(self, path: Path) -> None:
            path.mkdir(parents=True, exist_ok=True)
            (path / "codec_bpe.json").write_text("{}", encoding="utf-8")

        def evaluate(self, corpus, *, show_progress: bool):
            assert show_progress is False
            assert list(corpus) == [[[1], [2], [1], [2]]]
            return {"encoded_tokens": 1, "num_sequences": 1}

    monkeypatch.setattr(script, "source_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(script, "qwen_speaker_grid", lambda **_kwargs: FakeView())
    resolve_calls: list[tuple[str, object, object]] = []

    def resolve(entry, devices, *, overrides):
        resolve_calls.append((entry.key, devices, overrides))
        return SimpleNamespace(
            devices=("cpu",),
            implementations=(lambda: FakeBPE,),
        )

    monkeypatch.setattr(script._runtime, "resolve", resolve)
    config = _config(tmp_path, root=tmp_path / "grid")

    summary = script.run(config)

    artifact = config.artifact().path(root=config.bpe_root)
    manifest = json.loads((artifact / "meta.json").read_text(encoding="utf-8"))
    assert train_calls[0]["codebook_sizes"] == (8192,)
    assert resolve_calls == [
        (
            "audio_bpe.bicodec.semantic",
            "auto",
            script.AUDIO_BPE_OVERRIDES,
        )
    ]
    trainer = train_calls[0]["trainer"]
    assert isinstance(trainer, CodecBPETrainerSpec)
    assert trainer.max_frames == 1_000_000_000
    assert manifest["artifact"]["tokenizer"] == "bicodec"
    assert manifest["artifact"]["stream"] == "semantic"
    assert manifest["artifact"]["actual_vocab_size"] == 3
    assert manifest["trainer"]["identity"] == trainer.identity
    assert summary == {
        "actual_vocab_size": 3,
        "artifact_dir": str(artifact),
        "created": True,
        "eval": {"encoded_tokens": 1, "num_sequences": 1},
    }
    assert closed


def test_cli_uses_commands_and_cell_limit_name() -> None:
    args = script.parse_args(
        ["train", "--cell-limit", "7", "--no-show-progress"]
    )
    config = script.config_from_args(args)

    assert config.command == "train"
    assert config.devices == "auto"
    assert config.cell_limit == 7
    assert config.artifact().sample_limit == 7
    with pytest.raises(SystemExit):
        script.parse_args(["train", "--sample-limit", "7"])
    with pytest.raises(SystemExit):
        script.parse_args(["train", "--overwrite"])


def test_status_does_not_accept_or_resolve_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, root=tmp_path / "grid")
    config = script.BPEConfig(
        **{
            **config.__dict__,
            "command": "status",
            "devices": None,
        }
    )
    monkeypatch.setattr(script, "source_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(
        script._runtime,
        "resolve",
        lambda *_args, **_kwargs: pytest.fail("status resolved a BPE runtime"),
    )

    assert script.run(config)["exists"] is False
    with pytest.raises(SystemExit):
        script.parse_args(["status", "--devices", "cpu"])


def test_evaluate_resolves_runtime_once_and_uses_selected_implementation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = FakeDataset([sample(semantic=[1, 2], global_codes=[[3, 4]])])

    class FakeGrid:
        sealed = True
        cells = dataset

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeView:
        @staticmethod
        def load() -> FakeGrid:
            return FakeGrid()

    class FakeBPE:
        codebook_sizes = (8192,)
        vocab_size = 4

        @classmethod
        def from_pretrained(cls, _path: Path):
            return cls()

        def evaluate(self, corpus, *, show_progress: bool):
            assert list(corpus) == [[[1], [2]]]
            assert show_progress is False
            return {"encoded_tokens": 1, "num_sequences": 1}

    calls: list[tuple[str, object]] = []

    def resolve(entry, devices, *, overrides):
        assert overrides is script.AUDIO_BPE_OVERRIDES
        calls.append((entry.key, devices))
        return SimpleNamespace(
            devices=("cpu",),
            implementations=(lambda: FakeBPE,),
        )

    config = script.BPEConfig(
        **{
            **_config(tmp_path, root=tmp_path / "grid").__dict__,
            "command": "evaluate",
            "devices": "auto",
            "report": tmp_path / "evaluation.json",
        }
    )
    artifact = config.artifact()
    artifact_dir = artifact.path(root=config.bpe_root)
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "codec_bpe.json").write_text("{}", encoding="utf-8")
    artifact.write_manifest(
        artifact_dir,
        actual_vocab_size=4,
        source=_source(),
        trainer=config.trainer(),
    )
    monkeypatch.setattr(script, "source_contract", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(script, "qwen_speaker_grid", lambda **_kwargs: FakeView())
    monkeypatch.setattr(script._runtime, "resolve", resolve)

    result = script.run(config)

    assert calls == [("audio_bpe.bicodec.semantic", "auto")]
    assert result["eval"] == {"encoded_tokens": 1, "num_sequences": 1}
    assert config.report is not None and config.report.is_file()


def test_bpe_job_uses_the_resource_owned_train_entry() -> None:
    job = Path("jobs/wmt19/qwen_tts/speaker_grid/bpe.sh")
    content = job.read_text(encoding="utf-8")

    assert "exec \"$WORKSPACE_PYTHON\" -m scripts.wmt19.qwen_tts.bpe train" in content
    assert '"$@"' in content
    assert not Path("jobs/wmt19_tts/bpe/bicodec.sh").exists()


def test_speaker_grid_derived_jobs_share_the_versioned_variant() -> None:
    jobs = Path("jobs/wmt19/qwen_tts/speaker_grid")
    for name in ("bpe.sh", "bicodec.sh", "glm4.sh", "longcat.sh"):
        content = (jobs / name).read_text(encoding="utf-8")
        assert '"$QWEN_TTS_SPEAKER_GRID_VARIANT"' in content


def test_speaker_grid_jobs_forward_exact_roots_by_resource() -> None:
    jobs = Path("jobs/wmt19/qwen_tts/speaker_grid")
    for tokenizer in ("bicodec", "glm4", "longcat"):
        content = (jobs / f"{tokenizer}.sh").read_text(encoding="utf-8")
        assert '--input-root "$QWEN_TTS_SPEAKER_GRID_ROOT"' in content
        assert (
            f'--output-root "$QWEN_TTS_SPEAKER_GRID_{tokenizer.upper()}_ROOT"'
            in content
        )
    bpe = (jobs / "bpe.sh").read_text(encoding="utf-8")
    assert '--root "$QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT"' in bpe


def _config(tmp_path: Path, *, root: Path) -> script.BPEConfig:
    return script.BPEConfig(
        command="train",
        root=root,
        split="train",
        variant="train_0_10000",
        bpe_root=tmp_path / "bpe",
        vocab_size=100_000,
        min_frequency=0,
        max_token_length=None,
        cell_limit=None,
        max_frames=1_000_000_000,
        show_progress=False,
        devices="auto",
    )


def _source() -> dict[str, object]:
    return {
        "version": script.SOURCE_VERSION,
        "kind": "wmt19-qwen-speaker-grid",
        "split": "train",
        "input_id": "qwen-grid-input-v1",
        "provider_id": audio_tokenizer_binding("bicodec").provider_id,
        "output_id": "view-v1:qwen-grid",
        "manifest_digest": "sha256:manifest",
        "cell_prefix_digest": "sha256:prefix",
        "cell_count": 1,
        "selected_cell_count": 1,
    }


def sample(
    *,
    semantic: Sequence[int],
    global_codes: Sequence[Sequence[int]],
) -> Sample:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.tensor(semantic).unsqueeze(-1),
                    "global": torch.tensor(global_codes),
                }
            }
        )
    }


def _grid_sample() -> Sample:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.tensor([[1], [2]]),
                    "global": torch.tensor([[3], [4]]),
                }
            }
        ),
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: "hello", TextView.SPEAKERS: "vivian"},
            meta={TextMeta.SOURCE_INDEX: 7, TextMeta.LANG: Lang.ZH},
        ),
    }
