from anydataset.dataset import CostBatching

from scripts.wmt19.qwen_tts import translation_speech as script
from zhuyin.datasets.wmt19._qwen_translation_speech import QwenSpeechPromptCost


def test_cost_budget_enables_qwen_prompt_cost(tmp_path) -> None:
    args = script.parse_args(
        [
            "--branch",
            "zh-en",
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
    args = script.parse_args(["--branch", "en-zh", "--batch-size", "16"])

    assert script._costs(args) is None
    assert script._cost_batching(args) is None
    assert args.max_batch_memory is None
    assert args.oldest_pending_policy == "include"


def test_cost_budget_defaults_to_include_oldest_pending_sample() -> None:
    args = script.parse_args(["--branch", "zh-en", "--max-batch-memory", "800"])

    assert script._cost_batching(args) == CostBatching(oldest_pending_policy="include")
