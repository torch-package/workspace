from __future__ import annotations

# ruff: noqa: E402, I001

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.streaming_s2st.models import (
    LongCatCodec,
    QwenSourceTTS,
    QwenTranslation,
    translation_prompt,
)
from scripts.streaming_s2st.moss_process import MOSS_RUNTIME_PROFILE
from scripts.streaming_s2st.producer import (  # noqa: E402
    ProducerConfig,
    SelectedSeeds,
    _ensure_identity,
    _event_config,
    _physical_gpu_ids,
    _placements,
    _validate_config,
    run,
)
from speech_to_speech.datamodule.streaming import WorkspaceSnapshotLoader  # noqa: E402
from speech_to_speech.synthesis import (  # noqa: E402
    CodecPair,
    Components,
    SnapshotPublisher,
)
from zhuyin.datasets.wmt19 import wmt19  # noqa: E402


class _Seeds:
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> Sample:
        source, target = _languages(index)
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"source {index}"},
                meta={TextMeta.LANG: source},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(meta={TextMeta.LANG: target}),
        }

    def reference_translation(self, index: int) -> TextItem:
        _, target = _languages(index)
        return TextItem(
            views={TextView.TEXT: f"dataset {index}"},
            meta={TextMeta.LANG: target},
        )


class _SourceTTS:
    def __call__(self, texts: Sequence[TextItem]) -> Sequence[AudioItem]:
        return [_waveform(index) for index in range(len(texts))]


class _Translation:
    def __call__(
        self,
        texts: Sequence[TextItem],
        target_languages: Sequence[Lang],
    ) -> Sequence[TextItem]:
        return [
            TextItem(
                views={TextView.TEXT: f"model {_text(text)}"},
                meta={TextMeta.LANG: language},
            )
            for text, language in zip(texts, target_languages)
        ]


class _TargetTTS:
    def __call__(
        self,
        texts: Sequence[TextItem],
        references: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        return [_waveform(index + 10) for index in range(len(texts))]


class _Codec:
    def __call__(
        self,
        sources: Sequence[AudioItem],
        targets: Sequence[AudioItem],
    ) -> Sequence[CodecPair]:
        return [
            CodecPair(_longcat(index), _longcat(index + 10))
            for index in range(len(sources))
        ]


class _Tokenizer:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def apply_chat_template(self, messages: object, **kwargs: object) -> str:
        self.kwargs = kwargs
        return str(messages)


def test_workspace_producer_selection_publishes_model_text_and_reference_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    config = _config(tmp_path, expected_samples=2)
    selected = SelectedSeeds(  # type: ignore[arg-type]
        _Seeds(),
        pair_offset=1,
        pair_limit=1,
    )
    components = Components(
        source_tts=_SourceTTS(),
        translation=_Translation(),
        target_tts=_TargetTTS(),
        codec=_Codec(),
    )
    status = run(config, dataset=selected, components=components)

    publisher = SnapshotPublisher(
        tmp_path,
        stream_id=config.stream_id,
        expected_samples=2,
        codec="longcat",
        split="train",
        loader=WorkspaceSnapshotLoader(codec="longcat", split="train"),
    )
    published = publisher.feed.published([0, 1])

    assert status.seal is not None
    assert [item.reference_translation for item in published] == ["dataset 2", "dataset 3"]
    assert [_target(item.sample) for item in published] == [
        "model source 2",
        "model source 3",
    ]
    assert not (tmp_path / ".stage-cache" / "samples-000000000000-000000000002").exists()

    repeated = run(config, dataset=selected, components=components)
    assert repeated.seal is not None
    with pytest.raises(ValueError, match="existing stream identity"):
        run(
            replace(config, translation_revision="changed"),
            dataset=selected,
            components=components,
        )


def test_translation_prompt_disables_thinking_and_never_receives_reference() -> None:
    tokenizer = _Tokenizer()

    prompt = translation_prompt(
        "待翻译文本",
        source_language=Lang.ZH,
        target_language=Lang.EN,
        tokenizer=tokenizer,
    )

    assert "Chinese" in prompt
    assert "English" in prompt
    assert "待翻译文本" in prompt
    assert tokenizer.kwargs["enable_thinking"] is False


def test_stage_gpu_ids_map_logical_devices_to_visible_physical_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,5,6,7")

    assert _physical_gpu_ids("cuda:0") == (0,)
    assert _physical_gpu_ids("cuda:2") == (6,)
    assert _physical_gpu_ids("cpu") == ()


def test_target_tts_python_symlink_is_telemetry_only_identity(
    tmp_path: Path,
) -> None:
    first = tmp_path / "moss-python-a"
    second = tmp_path / "moss-python-b"
    first.symlink_to(sys.executable)
    second.symlink_to(sys.executable)
    config = replace(
        _config(tmp_path, expected_samples=2),
        target_tts_python=first,
    )

    _validate_config(config, require_target_tts_python=True)
    digest = _ensure_identity(config)
    repeated = replace(config, target_tts_python=second)

    assert _ensure_identity(repeated) == digest
    identity = json.loads(
        (tmp_path / "producer_identity.json").read_text(encoding="utf-8")
    )
    assert identity["schema"] == "workspace-streaming-s2st-producer-v2"
    assert identity["models"]["target_tts"]["runtime_profile"] == (
        MOSS_RUNTIME_PROFILE
    )
    assert "python_executable" not in identity["models"]["target_tts"]
    event = _event_config(config, _placements(config))
    assert event["target_tts_python_executable"] == os.path.abspath(first)


def test_target_tts_python_validation_rejects_missing_or_non_executable(
    tmp_path: Path,
) -> None:
    base = _config(tmp_path, expected_samples=2)
    with pytest.raises(ValueError, match="--target-tts-python is required"):
        _validate_config(base, require_target_tts_python=True)

    missing = replace(base, target_tts_python=tmp_path / "missing-python")
    with pytest.raises(ValueError, match="not a file"):
        _validate_config(missing, require_target_tts_python=True)

    non_executable = tmp_path / "python"
    non_executable.write_text("", encoding="utf-8")
    non_executable.chmod(0o600)
    with pytest.raises(ValueError, match="not executable"):
        _validate_config(
            replace(base, target_tts_python=non_executable),
            require_target_tts_python=True,
        )


def test_run_closes_only_owned_target_tts_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.streaming_s2st import producer

    selected = SelectedSeeds(  # type: ignore[arg-type]
        _Seeds(),
        pair_offset=1,
        pair_limit=1,
    )

    class ClosableTargetTTS(_TargetTTS):
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.close_calls = 0

        def __call__(
            self,
            texts: Sequence[TextItem],
            references: Sequence[AudioItem],
        ) -> Sequence[AudioItem]:
            if self.fail:
                raise RuntimeError("target TTS failed")
            return super().__call__(texts, references)

        def close(self) -> None:
            self.close_calls += 1

    def components(target_tts: ClosableTargetTTS) -> Components:
        return Components(
            source_tts=_SourceTTS(),
            translation=_Translation(),
            target_tts=target_tts,
            codec=_Codec(),
        )

    owned = ClosableTargetTTS()
    monkeypatch.setattr(
        producer,
        "_load_components",
        lambda *_args, **_kwargs: components(owned),
    )
    owned_config = replace(
        _config(tmp_path / "owned", expected_samples=2),
        target_tts_python=Path(sys.executable),
    )
    run(owned_config, dataset=selected)
    assert owned.close_calls == 1

    failed = ClosableTargetTTS(fail=True)
    monkeypatch.setattr(
        producer,
        "_load_components",
        lambda *_args, **_kwargs: components(failed),
    )
    failed_config = replace(
        _config(tmp_path / "failed", expected_samples=2),
        target_tts_python=Path(sys.executable),
    )
    with pytest.raises(RuntimeError, match="target TTS failed"):
        run(failed_config, dataset=selected)
    assert failed.close_calls == 1

    injected = ClosableTargetTTS()
    injected_config = _config(tmp_path / "injected", expected_samples=2)
    run(injected_config, dataset=selected, components=components(injected))
    assert injected.close_calls == 0


def test_moss_models_import_without_training_package() -> None:
    command = (
        "import sys; "
        "sys.modules['speech_to_speech'] = None; "
        "import scripts.streaming_s2st.models"
    )

    subprocess.run(
        [sys.executable, "-c", command],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ.copy(),
        check=True,
        capture_output=True,
        text=True,
    )


def test_qwen_source_tts_uses_pinned_revision_and_language_speakers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anytrain.tts import qwen as qwen_module
    from scripts.streaming_s2st import models

    loaded: dict[str, object] = {}
    called: dict[str, object] = {}

    class Backend:
        def synthesize_custom_voice(self, values: object, **kwargs: object) -> object:
            called.update({"values": values, **kwargs})
            return [
                SimpleNamespace(waveform=torch.ones(1, 16), sample_rate=24_000),
                SimpleNamespace(waveform=torch.ones(1, 16), sample_rate=24_000),
            ]

    class Loader:
        @staticmethod
        def from_pretrained(model: object, **kwargs: object) -> Backend:
            loaded.update({"model": model, **kwargs})
            return Backend()

    monkeypatch.setattr(qwen_module, "QwenCustomVoiceTTS", Loader)
    monkeypatch.setattr(
        models,
        "_snapshot_source",
        lambda _model, _revision: "/snapshots/qwen-tts",
    )
    adapter = QwenSourceTTS(
        model="qwen-tts",
        revision="source-revision",
        device="cpu",
        zh_speaker="vivian",
        en_speaker="ryan",
    )

    outputs = adapter([_text_item("你好", Lang.ZH), _text_item("hello", Lang.EN)])

    assert loaded["revision"] == "source-revision"
    assert loaded["model"] == "/snapshots/qwen-tts"
    assert called["speakers"] == ["vivian", "ryan"]
    assert called["languages"] == ["Chinese", "English"]
    assert [item.meta[AudioMeta.SPEAKER_ID] for item in outputs] == [
        "vivian",
        "ryan",
    ]


def test_longcat_uses_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    from anytrain.codec import longcat as longcat_module

    loaded: dict[str, object] = {}

    class Backend:
        def encode(self, waveform: object, sample_rate: object) -> torch.Tensor:
            del waveform, sample_rate
            return torch.zeros(1, 3, 4, dtype=torch.long)

    class Loader:
        @staticmethod
        def from_pretrained(**kwargs: object) -> Backend:
            loaded.update(kwargs)
            return Backend()

    monkeypatch.setattr(longcat_module, "LongCat", Loader)
    adapter = LongCatCodec(
        device="cpu",
        revision="longcat-revision",
        cache_dir="/cache",
    )

    pairs = adapter([_waveform(1)], [_waveform(2)])

    assert loaded == {
        "cache_dir": "/cache",
        "device": "cpu",
        "revision": "longcat-revision",
    }
    assert pairs[0].source.views[AudioView.LONGCAT].shape == (3, 4)


def test_translation_model_revision_and_bfloat16_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers
    from scripts.streaming_s2st import models

    loaded: dict[str, object] = {}

    class Batch(dict[str, torch.Tensor]):
        def to(self, _device: object) -> Batch:
            return self

    class Tokenizer:
        padding_side = "right"
        pad_token_id = None
        pad_token = None
        eos_token = "<eos>"

        def apply_chat_template(self, _messages: object, **_kwargs: object) -> str:
            return "prompt"

        def __call__(self, prompts: object, **_kwargs: object) -> Batch:
            count = len(prompts) if isinstance(prompts, list) else 1
            return Batch(input_ids=torch.ones(count, 2, dtype=torch.long))

        def batch_decode(self, values: object, **_kwargs: object) -> list[str]:
            count = len(values) if isinstance(values, torch.Tensor) else 1
            return ["translated"] * count

    class Model:
        def eval(self) -> Model:
            return self

        def generate(self, **inputs: object) -> torch.Tensor:
            input_ids = inputs["input_ids"]
            assert isinstance(input_ids, torch.Tensor)
            return torch.cat(
                (input_ids, torch.full((input_ids.shape[0], 1), 2)),
                dim=1,
            )

    def tokenizer_loader(model: object, **kwargs: object) -> Tokenizer:
        loaded.update({"tokenizer_model": model, "tokenizer_kwargs": kwargs})
        return Tokenizer()

    def model_loader(model: object, **kwargs: object) -> Model:
        loaded.update({"model": model, "model_kwargs": kwargs})
        return Model()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        model_loader,
    )
    monkeypatch.setattr(
        models,
        "_snapshot_source",
        lambda _model, _revision: "/snapshots/qwen-translation",
    )
    adapter = QwenTranslation(
        model="qwen",
        revision="translation-revision",
        device="cpu",
    )

    outputs = adapter([_text_item("你好", Lang.ZH)], [Lang.EN])

    assert loaded["tokenizer_model"] == "/snapshots/qwen-translation"
    assert loaded["model"] == "/snapshots/qwen-translation"
    assert loaded["tokenizer_kwargs"] == {"revision": "translation-revision"}
    model_kwargs = loaded["model_kwargs"]
    assert isinstance(model_kwargs, dict)
    assert model_kwargs["revision"] == "translation-revision"
    assert model_kwargs["dtype"] is torch.bfloat16
    assert _text(outputs[0]) == "translated"

    with pytest.raises(ValueError, match="bfloat16"):
        QwenTranslation(
            model="qwen",
            revision="translation-revision",
            device="cpu",
            dtype="float16",
        )


def test_snapshot_source_resolves_one_pinned_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub
    from scripts.streaming_s2st import models

    download = Mock(return_value="/cache/snapshots/revision")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    assert models._snapshot_source("organization/model", "revision") == (
        "/cache/snapshots/revision"
    )
    download.assert_called_once_with(
        repo_id="organization/model",
        revision="revision",
    )


def test_snapshot_source_keeps_an_existing_local_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub
    from scripts.streaming_s2st import models

    root = tmp_path / "snapshot"
    root.mkdir()
    download = Mock(side_effect=AssertionError("local snapshots must not download"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    assert models._snapshot_source(root, "revision") == str(root.resolve())
    download.assert_not_called()


def _config(root: Path, *, expected_samples: int) -> ProducerConfig:
    return ProducerConfig(
        root=root,
        stream_id="workspace-producer-test",
        expected_samples=expected_samples,
        codec="longcat",
        split="train",
        filter=wmt19.Filter.DEFAULT,
        pair_offset=1,
        pair_limit=1,
        batch_size=2,
        source_tts_model="source",
        source_tts_revision="source-revision",
        translation_model="translation",
        translation_revision="translation-revision",
        target_tts_model="target",
        target_tts_revision="target-revision",
        target_tts_python=None,
        target_codec_model="target-codec",
        target_codec_revision="target-codec-revision",
        source_zh_speaker="vivian",
        source_en_speaker="ryan",
        source_tts_device="cpu",
        translation_device="cpu",
        target_tts_device="cpu",
        codec_device="cpu",
        dtype="bfloat16",
        attn_implementation=None,
        translation_max_new_tokens=32,
        target_tts_max_new_tokens=64,
        target_reference_seconds=8.0,
        longcat_cache_dir=None,
        longcat_revision="longcat-revision",
        gpu_sample_interval_seconds=0,
    )


def _languages(index: int) -> tuple[Lang, Lang]:
    return (Lang.ZH, Lang.EN) if index % 2 == 0 else (Lang.EN, Lang.ZH)


def _waveform(value: int) -> AudioItem:
    return AudioItem(
        views={
            AudioView.WAVEFORM: (
                torch.full((1, 32), float(value + 1) / 100.0),
                16_000,
            )
        }
    )


def _longcat(value: int) -> AudioItem:
    columns = [
        torch.full((4,), value % 8192, dtype=torch.long),
        *(torch.full((4,), value % 8100, dtype=torch.long) for _ in range(3)),
    ]
    return AudioItem(views={AudioView.LONGCAT: torch.stack(columns, dim=1)})


def _text(item: TextItem) -> str:
    value = item.views[TextView.TEXT]
    assert isinstance(value, str)
    return value


def _text_item(text: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: language},
    )


def _target(sample: Sample) -> str:
    item = sample[Role.TARGET, Modality.TEXT]
    assert isinstance(item, TextItem)
    return _text(item)
