"""Register and observe independently materialized workspace assets."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from anydataset.store import MaterializationStatus

Parameter = str | int | float | bool | None


class MaterializedAsset(Protocol):
    """Atomic resource whose durable state can be inspected without loading it."""

    def load(self) -> object: ...

    def status(self) -> MaterializationStatus: ...


AssetT = TypeVar("AssetT", bound=MaterializedAsset)
Factory = Callable[..., MaterializedAsset]


@dataclass(frozen=True)
class AssetObservation:
    """Durable state inferred from one registered materialization instance."""

    output_dir: Path
    state: str
    completed_samples: int
    expected_samples: int | None
    sealed: bool


@dataclass(frozen=True)
class RegisteredAsset:
    """One source-owned atomic asset instance and its structured identity."""

    family: str
    parameters: tuple[tuple[str, Parameter], ...]
    entry: str
    factory: Factory

    def build(self) -> MaterializedAsset:
        """Construct the registered resource through its public read entrance."""

        return self.factory(**dict(self.parameters))

    def observe(self) -> AssetObservation:
        """Infer materialization state from committed data and its seal marker."""

        status = self.build().status()
        if not isinstance(status, MaterializationStatus):
            raise TypeError(
                f"registered asset {self.entry} status() must return MaterializationStatus."
            )
        if status.sealed:
            state = "completed"
        elif status.completed_samples > 0:
            state = "generating"
        else:
            state = "empty"
        return AssetObservation(
            output_dir=status.output_dir,
            state=state,
            completed_samples=status.completed_samples,
            expected_samples=status.expected_samples,
            sealed=status.sealed,
        )


class AssetRegistry:
    """Store strict parameterized registrations for atomic workspace resources."""

    def __init__(self) -> None:
        self._assets: list[RegisteredAsset] = []
        self._identities: set[tuple[str, tuple[tuple[str, Parameter], ...]]] = set()
        self._parameters: dict[str, tuple[str, ...]] = {}

    def register(
        self,
        family: str,
        variants: Sequence[Mapping[str, Parameter]],
        factory: Factory,
    ) -> None:
        """Register all declared variants for one public resource factory."""

        normalized_family = _family(family)
        if not variants:
            raise ValueError(f"asset family {normalized_family!r} must declare variants.")
        entry = f"{factory.__module__}.{factory.__qualname__}"
        signature = inspect.signature(factory)
        expected: tuple[str, ...] | None = self._parameters.get(normalized_family)
        additions: list[RegisteredAsset] = []
        identities: set[tuple[str, tuple[tuple[str, Parameter], ...]]] = set()
        for variant in variants:
            parameters = _parameters(variant)
            names = tuple(name for name, _value in parameters)
            if expected is None:
                expected = names
            elif names != expected:
                raise ValueError(
                    f"asset family {normalized_family!r} variants must use exactly "
                    f"the parameters {expected!r}."
                )
            try:
                signature.bind(**dict(parameters))
            except TypeError as error:
                raise TypeError(
                    f"asset parameters for {entry} do not match its public entrance: {error}"
                ) from error
            identity = (normalized_family, parameters)
            if identity in self._identities or identity in identities:
                raise ValueError(
                    f"duplicate asset instance {normalized_family!r} with "
                    f"parameters {dict(parameters)!r}."
                )
            identities.add(identity)
            additions.append(
                RegisteredAsset(
                    family=normalized_family,
                    parameters=parameters,
                    entry=entry,
                    factory=factory,
                )
            )
        assert expected is not None
        self._parameters[normalized_family] = expected
        self._identities.update(identities)
        self._assets.extend(additions)

    def assets(self) -> tuple[RegisteredAsset, ...]:
        """Return registered atomic instances in declaration order."""

        return tuple(self._assets)


_REGISTRY = AssetRegistry()


def asset(
    family: str,
    *,
    variants: Sequence[Mapping[str, Parameter]],
) -> Callable[[Callable[..., AssetT]], Callable[..., AssetT]]:
    """Register parameterized atomic resources when their read module is imported."""

    def decorate(factory: Callable[..., AssetT]) -> Callable[..., AssetT]:
        _REGISTRY.register(family, variants, factory)
        return factory

    return decorate


def registered_assets() -> tuple[RegisteredAsset, ...]:
    """Return all source-owned atomic resource instances imported in this process."""

    return _REGISTRY.assets()


def _family(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or value.startswith("/")
        or value.endswith("/")
        or "//" in value
    ):
        raise ValueError(f"invalid asset family: {value!r}.")
    return value


def _parameters(values: Mapping[str, Parameter]) -> tuple[tuple[str, Parameter], ...]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("asset variant parameters must be a non-empty mapping.")
    result: list[tuple[str, Parameter]] = []
    for name, value in values.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError(f"invalid asset parameter name: {name!r}.")
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise TypeError(
                f"asset parameter {name!r} must be a JSON scalar, got "
                f"{type(value).__name__}."
            )
        result.append((name, value))
    return tuple(result)


__all__ = [
    "AssetObservation",
    "AssetRegistry",
    "MaterializedAsset",
    "RegisteredAsset",
    "asset",
    "registered_assets",
]
