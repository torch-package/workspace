from __future__ import annotations

from pathlib import Path

import pytest

from zhuyin import audio_tokenizers
from zhuyin.tokenizers import codec_bpe
from zhuyin.tokenizers._codec_bpe_artifact import (
    CONFIGS,
    CodecBPEConfig,
    artifact_name,
    artifact_path,
)


def test_longcat_bpe_path_uses_static_bpe_root(monkeypatch) -> None:
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.delenv("BPE_CACHE_DIR", raising=False)

    path = codec_bpe.codec_bpe_path()

    assert path == Path("/data/static/bpe/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192")


def test_longcat_bpe_path_respects_env_cache(monkeypatch) -> None:
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setenv("BPE_CACHE_DIR", "/cache")

    path = codec_bpe.codec_bpe_path()

    assert path == Path("/cache/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192")


def test_artifact_name_matches_speech_to_speech_runtime() -> None:
    assert (
        artifact_name(
            vocab_size=100_000,
            codebook_sizes=(8192,),
        )
        == "vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )


def test_artifact_name_includes_non_default_bpe_trainer_params() -> None:
    assert (
        artifact_name(
            vocab_size=8192,
            min_frequency=2,
            max_token_length=32,
            codebook_sizes=(8192,),
        )
        == "vocab_8192_minfreq_2_maxlen_32_codes_8192"
    )


def test_bpe_config_exposes_parameter_leaf_and_relative_artifact_path() -> None:
    config = CodecBPEConfig(
        vocab_size=8192,
        min_frequency=2,
        max_token_length=32,
        sample_limit=1000,
    )

    assert config.name == "vocab_8192_minfreq_2_maxlen_32_codes_8192_samples_1000"
    assert config.path == Path(
        "longcat/vocab_8192_minfreq_2_maxlen_32_codes_8192_samples_1000"
    )


def test_registered_bpe_configs_cover_the_prepared_vocab_sizes() -> None:
    assert tuple(config.vocab_size for config in CONFIGS) == (100_000, 10_000, 1_000)
    assert tuple(config.name for config in CONFIGS) == (
        "vocab_100k_minfreq_0_maxlen_none_codes_8192",
        "vocab_10k_minfreq_0_maxlen_none_codes_8192",
        "vocab_1k_minfreq_0_maxlen_none_codes_8192",
    )


def test_public_audio_tokenizer_bpe_loads_the_named_parameter_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[Path] = []
    tokenizer = object()
    monkeypatch.setattr(
        codec_bpe,
        "codec_bpe",
        lambda path: loaded.append(Path(path)) or tokenizer,
    )

    result = audio_tokenizers.bpe("longcat", vocab_size=10_000, root="/cache")

    assert result is tokenizer
    assert loaded == [Path("/cache/longcat/vocab_10k_minfreq_0_maxlen_none_codes_8192")]


def test_public_audio_tokenizer_bpe_rejects_unknown_codec() -> None:
    with pytest.raises(ValueError, match="available codecs: longcat"):
        audio_tokenizers.bpe("unknown")


@pytest.mark.parametrize("codec_name", ("", ".", "..", "longcat/escape", "longcat\\escape"))
def test_bpe_config_rejects_unsafe_codec_path_segment(codec_name: str) -> None:
    with pytest.raises(ValueError, match="path segment"):
        CodecBPEConfig(codec_name=codec_name)


@pytest.mark.parametrize(
    ("parameters", "message"),
    (
        ({"vocab_size": 0}, "vocab_size"),
        ({"min_frequency": -1}, "min_frequency"),
        ({"max_token_length": 0}, "max_token_length"),
        ({"codebook_sizes": ()}, "codebook_sizes"),
        ({"codebook_sizes": (8192, 0)}, "codebook_sizes item"),
        ({"sample_limit": 0}, "sample_limit"),
    ),
)
def test_bpe_config_rejects_invalid_parameters(
    parameters: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CodecBPEConfig(**parameters)  # type: ignore[arg-type]


def test_longcat_bpe_path_respects_explicit_root_and_artifact() -> None:
    artifact = artifact_path(
        vocab_size=8192,
        min_frequency=2,
        max_token_length=32,
        sample_limit=1000,
    )
    path = codec_bpe.codec_bpe_path(root="/cache", artifact=artifact)

    assert path == Path("/cache/longcat/vocab_8192_minfreq_2_maxlen_32_codes_8192_samples_1000")


def test_longcat_bpe_path_rejects_absolute_artifact() -> None:
    with pytest.raises(ValueError, match="relative"):
        codec_bpe.codec_bpe_path(root="/cache", artifact="/artifact")


def test_longcat_bpe_path_rejects_parent_traversal() -> None:
    with pytest.raises(ValueError, match="within the BPE root"):
        codec_bpe.codec_bpe_path(root="/cache", artifact="longcat/../../artifact")
