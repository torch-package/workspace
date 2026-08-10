import pytest
from anydataset.dataset import CostBatching

from scripts.wmt19.qwen_tts import translation_speech as script
from zhuyin.datasets.wmt19._qwen_translation_speech import QwenSpeechPromptCost


def test_cost_budget_enables_qwen_prompt_cost(tmp_path) -> None:
    args = script.parse_args(
        [
            "--branch",
            "zh-en",
            "--provider",
            "qwen",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--max-batch-memory",
            "768",
            "--cost-aggregation",
            "padded_max",
            "--planning-window",
            "64",
            "--max-padding-ratio",
            "0.1",
            "--oldest-pending-policy",
            "include",
        ]
    )

    costs = script._costs(args)

    assert isinstance(costs, QwenSpeechPromptCost)
    assert costs.cache_dir == tmp_path / "cache"
    assert costs.local_files_only
    assert args.max_batch_memory == 768
    assert script._cost_batching(args) == CostBatching(
        cost_aggregation="padded_max",
        planning_window=64,
        max_padding_ratio=0.1,
        oldest_pending_policy="include",
    )


def test_fixed_batch_leaves_qwen_prompt_cost_disabled() -> None:
    args = script.parse_args(
        [
            "--branch",
            "en-zh",
            "--provider",
            "qwen",
            "--qwen-lineage",
            "random_v2",
            "--speaker-seed",
            "7",
            "--batch-size",
            "16",
        ]
    )

    assert script._costs(args) is None
    assert script._cost_batching(args) is None
    assert args.max_batch_memory is None
    assert args.oldest_pending_policy == "include"
    assert args.qwen_lineage == "random_v2"
    assert args.speaker_seed == 7


def test_cost_budget_defaults_to_include_oldest_pending_sample() -> None:
    args = script.parse_args(
        ["--branch", "zh-en", "--provider", "qwen", "--max-batch-memory", "800"]
    )

    assert script._cost_batching(args) == CostBatching(oldest_pending_policy="include")


def test_default_provider_is_cosyvoice3() -> None:
    args = script.parse_args(["--branch", "zh-en"])

    assert args.provider == "cosyvoice3"
    assert args.reference_seconds == 3.0


def test_cosyvoice_accepts_explicit_reference_identity(tmp_path) -> None:
    args = script.parse_args(
        [
            "--branch",
            "zh-en",
            "--reference-audio",
            str(tmp_path / "reference.wav"),
            "--reference-text",
            "reference transcript",
            "--reference-id",
            "speaker-a-v1",
            "--load-vllm",
            "--max-concurrency",
            "4",
        ]
    )

    assert args.reference_id == "speaker-a-v1"
    assert args.load_vllm
    assert args.max_concurrency == 4


def test_legacy_provider_rejects_reference_identity() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--reference-id",
                "speaker-a-v1",
            ]
        )


def test_cycle_lineage_rejects_random_speaker_seed() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--qwen-lineage",
                "cycle_v1",
                "--speaker-seed",
                "0",
            ]
        )


def test_concurrent_batching_requires_cosyvoice_vllm() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(["--branch", "zh-en", "--max-concurrency", "2"])
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--load-vllm",
                "--max-concurrency",
                "2",
            ]
        )
