from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from anydataset.dataset import MapStyleABC
from anydataset.store import (
    MaterializationStatus,
    MaterializedModalityBinding,
    MaterializedViewAccess,
)
from anydataset.types import AudioMeta, AudioView, Modality, Role, Sample, TextItem, TextView

from scripts.wmt19.qwen_tts import source_speech as script
from zhuyin.datasets.wmt19 import synthesis as synthesis_module
from zhuyin.datasets.wmt19 import wmt19 as wmt19_module
from zhuyin.datasets.wmt19.wmt19 import WMT19


class _Source(MapStyleABC):
    def __init__(self) -> None:
        self.closed = False

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"source-{index}"}
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"target-{index}"}
            ),
        }

    def sample_id(self, index: int) -> str:
        return f"wmt19-validation-{index}"

    def close(self) -> None:
        self.closed = True


def test_qwen_source_speech_assigns_one_cycled_speaker_per_pair(
    monkeypatch,
) -> None:
    source = _Source()
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: source,
    )
    speech = WMT19(split="validation").synthesize("qwen")

    dataset = speech._input_factory()()
    first = dataset[0]
    second = dataset[1]

    assert cast(TextItem, first[Role.SOURCE, Modality.TEXT]).views[TextView.SPEAKERS] == "vivian"
    assert cast(TextItem, first[Role.TARGET, Modality.TEXT]).views[TextView.SPEAKERS] == "vivian"
    assert cast(TextItem, second[Role.SOURCE, Modality.TEXT]).views[TextView.SPEAKERS] == "ryan"
    assert cast(TextItem, second[Role.TARGET, Modality.TEXT]).views[TextView.SPEAKERS] == "ryan"
    assert dataset.sample_id(1) == "wmt19-validation-1"
    dataset.close()
    assert source.closed


def test_qwen_source_speech_has_an_isolated_validation_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(synthesis_module, "datasets_home", lambda: tmp_path / "datasets")
    monkeypatch.setattr(synthesis_module, "dynamic_home", lambda: tmp_path / "dynamic")
    speech = WMT19(split="validation").synthesize(
        "qwen",
        local_files_only=True,
        max_concurrency=4,
    )

    assert speech._output_dir() == (
        tmp_path / "datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation"
    )
    assert speech._staging_dir() == (
        tmp_path
        / "dynamic/anydataset/materialize/wmt19/text_to_speech/qwen/"
        "cycle-v3/waveform/validation"
    )
    assert speech._provider_factory().provider_id.startswith(
        "qwen-wmt19-source-speech-v1:"
    )
    assert speech._input_id().startswith("wmt19-qwen-source-speech-input-v1:")
    assert speech._waveform_input_id().startswith("wmt19-qwen-waveform-v1:")
    assert (
        WMT19(split="validation")
        .synthesize("qwen", speaker_ids=("vivian",))
        ._input_id()
        != speech._input_id()
    )

    schema = speech._speech_schema(AudioView.FILE)
    for role in (Role.SOURCE, Role.TARGET):
        requirement = schema[role, Modality.AUDIO]
        assert requirement.views == frozenset({AudioView.FILE})
        assert requirement.meta == frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID})

    write_binding = speech._binding(
        MaterializedViewAccess.WRITE,
        provider_factory=speech._provider_factory(),
    )
    read_binding = speech._complete_factory()._binding()
    assert isinstance(write_binding, MaterializedModalityBinding)
    assert isinstance(read_binding, MaterializedModalityBinding)
    assert write_binding.roles == frozenset({Role.SOURCE, Role.TARGET})
    assert read_binding.roles == frozenset({Role.SOURCE, Role.TARGET})

    tokenized = speech._tokenization_binding("bicodec")
    assert tokenized.output_dir == (
        tmp_path
        / "datasets/wmt19/text_to_speech/qwen/cycle-v3/tokenizer/bicodec/validation"
    )
    assert tokenized.staging_dir == (
        tmp_path
        / "dynamic/anydataset/materialize/wmt19/text_to_speech/qwen/"
        "cycle-v3/tokenizer/bicodec/validation"
    )
    assert tokenized.dataset_id == "validation"


def test_qwen_source_speech_rejects_cross_provider_options() -> None:
    try:
        WMT19().synthesize("qwen", prompt_audio="reference.wav")
    except ValueError as error:
        assert "prompt_audio" in str(error)
    else:
        raise AssertionError("Qwen source speech accepted a reference-audio option")

    try:
        WMT19().synthesize("cosyvoice3", speaker_ids=("vivian",))
    except ValueError as error:
        assert "speaker_ids" in str(error)
    else:
        raise AssertionError("CosyVoice source speech accepted Qwen speaker ids")


def test_source_speech_cli_defaults_to_native_validation(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    class FakeSpeech:
        def status(self) -> MaterializationStatus:
            return MaterializationStatus(tmp_path / "speech", 3981, 0, False)

    class FakeSource:
        def synthesize(self, provider: str, **options: Any) -> FakeSpeech:
            calls.update(provider=provider, **options)
            return FakeSpeech()

    def source(*, split: str) -> FakeSource:
        calls["split"] = split
        return FakeSource()

    monkeypatch.setattr(script, "WMT19", source)
    args = script.parse_args(["status"])

    summary = script.run(args)

    assert calls["split"] == "validation"
    assert calls["provider"] == "qwen"
    assert calls["speaker_ids"] == ("vivian", "ryan")
    assert cast(dict[str, object], summary["status"])["expected_samples"] == 3981


def test_source_validation_job_fixes_semantic_axes() -> None:
    job = Path("jobs/wmt19/qwen_tts/source_validation_speech.sh")
    content = job.read_text(encoding="utf-8")

    assert job.stat().st_mode & 0o111
    assert 'jobs_require_profile "jobs/wmt19/qwen_tts/source_validation_speech.sh" "vllm_omni"' in content
    assert "-m scripts.wmt19.qwen_tts.source_speech produce" in content
    assert "--split validation" in content
    assert "--speaker-id vivian" in content
    assert "--speaker-id ryan" in content
    assert "--max-new-samples 3981" in content
    assert "QWEN_TTS_" not in content
    assert '"$@"' in content
