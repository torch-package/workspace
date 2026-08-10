import pytest

from scripts.wmt19.qwen_tts import translation_speech_tokenizer as script


def test_translation_speech_tokenizer_defaults_are_tokenizer_specific() -> None:
    glm4 = script.config_from_args(
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--tokenizer",
                "glm4",
                "--status",
            ]
        )
    )
    bicodec = script.config_from_args(
        script.parse_args(
            [
                "--branch",
                "en-zh",
                "--tokenizer",
                "bicodec",
                "--status",
            ]
        )
    )

    assert glm4.batch_size == 16
    assert bicodec.batch_size == 24
    assert glm4.device == "cuda:0"
    assert glm4.status
    assert glm4.qwen_lineage is None
    assert glm4.speaker_seed is None


def test_translation_speech_tokenizer_accepts_explicit_random_lineage() -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--tokenizer",
                "glm4",
                "--qwen-lineage",
                "random_v2",
                "--speaker-seed",
                "11",
                "--status",
            ]
        )
    )

    assert config.qwen_lineage == "random_v2"
    assert config.speaker_seed == 11


def test_translation_speech_tokenizer_rejects_cpu_producer() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--tokenizer",
                "glm4",
                "--device",
                "cpu",
            ]
        )
