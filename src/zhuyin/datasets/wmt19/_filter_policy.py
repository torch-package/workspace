"""Pinned WMT19 filter policies and their committed-decision bindings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from types import MappingProxyType

from anydataset import FilterRule, Lang, Preset
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionView, FilterFactory, FilterPipeline
from anydataset.quality.translation import TranslationQuality

from zhuyin import _runtime

from ._quality import model_v1_rule, model_v2_rule

DEFAULT_FILTER_RULE = "translation_quality_rules_v2"
DEFAULT_FILTER_LABEL = "accept"
DEFAULT_DECISION_SAMPLES = 100_000


class Filter(StrEnum):
    """Published WMT19 filter policies."""

    DEFAULT = auto()
    MODEL_V1 = auto()
    MODEL_V2 = auto()


class Execution(StrEnum):
    """Workspace execution profile selected independently of rule identity."""

    LIGHTWEIGHT = auto()
    MODEL = auto()


@dataclass(frozen=True)
class RuleCapability:
    """Semantic identity a runtime filter implementation must preserve."""

    name: str
    rule_id: str
    version: str | None
    content_id: str | None


@dataclass(frozen=True)
class Stage:
    """One published rule and its fixed decision-catalog contract."""

    key: str
    rule: FilterRule
    labels: tuple[str, ...]
    metrics: bool
    execution: Execution

    def runtime_entry(self) -> _runtime.Entry[FilterFactory]:
        """Return the implementation entry for this immutable rule identity."""

        return _runtime.Entry(
            key=f"wmt19.filter.{self.key}",
            capability=RuleCapability(
                name=self.rule.name,
                rule_id=self.rule.rule_id,
                version=self.rule.version,
                content_id=self.rule.content_id,
            ),
            base=self.rule.factory,
        )

    def with_factory(self, factory: FilterFactory) -> FilterRule:
        """Bind a selected implementation without changing decision identity."""

        return FilterRule(
            self.rule.name,
            factory,
            rule_id=self.rule.rule_id,
            version=self.rule.version,
            content_id=self.rule.content_id,
        )

    def bind(
        self,
        *,
        dataset_factory: Callable[[], MapStyleABC],
        input_id: str | None,
        max_new_samples: int = DEFAULT_DECISION_SAMPLES,
        factory: FilterFactory | None = None,
    ) -> DecisionView:
        rule = self.rule if factory is None else self.with_factory(factory)
        return rule.bind(
            dataset_factory=dataset_factory,
            labels=self.labels,
            input_id=input_id,
            metrics=self.metrics,
            max_new_samples=max_new_samples,
        )


@dataclass(frozen=True)
class Policy:
    """One named ordered policy over a complete WMT19 source universe."""

    name: Filter
    stages: tuple[Stage, ...]
    pipeline: FilterPipeline

    def decisions(
        self,
        *,
        dataset_factory: Callable[[], MapStyleABC],
        input_id: str | None,
        max_new_samples: int = DEFAULT_DECISION_SAMPLES,
        factories: Mapping[str, FilterFactory] | None = None,
    ) -> tuple[DecisionView, ...]:
        if factories is not None:
            expected = {stage.key for stage in self.stages}
            if set(factories) != expected:
                raise ValueError(
                    "policy runtime factories must exactly match its stage keys."
                )
        return tuple(
            stage.bind(
                dataset_factory=dataset_factory,
                input_id=input_id,
                max_new_samples=max_new_samples,
                factory=None if factories is None else factories[stage.key],
            )
            for stage in self.stages
        )


@dataclass(frozen=True)
class QualityFactory:
    """Construct the published deterministic zh-en quality predicate."""

    def __call__(self) -> TranslationQuality:
        return TranslationQuality.from_preset(
            Preset.WMT19,
            source_lang=Lang.ZH,
            target_lang=Lang.EN,
        )


def build_policy(name: Filter, stages: tuple[Stage, ...]) -> Policy:
    pipeline = FilterPipeline()
    for stage in stages:
        pipeline = pipeline.append(
            stage.rule,
            labels=stage.labels,
            metrics=stage.metrics,
        )
    return Policy(name=name, stages=stages, pipeline=pipeline)


LIGHTWEIGHT = Stage(
    key="lightweight",
    rule=FilterRule(DEFAULT_FILTER_RULE, QualityFactory()),
    labels=(DEFAULT_FILTER_LABEL,),
    metrics=False,
    execution=Execution.LIGHTWEIGHT,
)
MODEL_V1 = Stage(
    key="model_v1",
    rule=model_v1_rule(),
    labels=(DEFAULT_FILTER_LABEL,),
    metrics=True,
    execution=Execution.MODEL,
)
MODEL_V2 = Stage(
    key="model_v2",
    rule=model_v2_rule(),
    labels=(DEFAULT_FILTER_LABEL,),
    metrics=True,
    execution=Execution.MODEL,
)

POLICIES = MappingProxyType(
    {
        Filter.DEFAULT: build_policy(Filter.DEFAULT, (LIGHTWEIGHT,)),
        Filter.MODEL_V1: build_policy(Filter.MODEL_V1, (LIGHTWEIGHT, MODEL_V1)),
        Filter.MODEL_V2: build_policy(Filter.MODEL_V2, (MODEL_V2,)),
    }
)
FILTER_OVERRIDES: _runtime.Overrides[FilterFactory] = _runtime.Overrides()


def policy(value: Filter | str = Filter.DEFAULT) -> Policy:
    """Resolve one complete published policy without performing I/O."""

    return POLICIES[Filter(value)]


__all__ = [
    "DEFAULT_DECISION_SAMPLES",
    "DEFAULT_FILTER_LABEL",
    "DEFAULT_FILTER_RULE",
    "Execution",
    "FILTER_OVERRIDES",
    "Filter",
    "Policy",
    "RuleCapability",
    "Stage",
    "policy",
]
