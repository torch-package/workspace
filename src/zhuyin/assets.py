"""Declare independently materialized workspace assets."""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Protocol

from anydataset.store import MaterializationStatus

Parameter = str | int | float | bool | None
Parameters = tuple[tuple[str, Parameter], ...]


class MaterializedAsset(Protocol):
    """Atomic resource whose durable state can be inspected without loading it."""

    def load(self) -> object: ...

    def status(self) -> MaterializationStatus: ...


Factory = Callable[..., MaterializedAsset]


@dataclass(frozen=True)
class MaterializedAssetDeclaration:
    """One source-owned family declaration with canonical immutable variants."""

    family: str
    variants: tuple[Parameters, ...]
    factory: Factory

    @classmethod
    def create(
        cls,
        family: str,
        *,
        variants: Sequence[Mapping[str, Parameter]],
        factory: Factory,
    ) -> MaterializedAssetDeclaration:
        """Validate and canonicalize variants in the factory signature order."""

        normalized_family = _family(family)
        if not variants:
            raise ValueError(f"asset family {normalized_family!r} must declare variants.")
        signature = _signature(factory)
        return cls(
            family=normalized_family,
            variants=tuple(
                _parameters(variant, signature=signature, entry=_entry(factory))
                for variant in variants
            ),
            factory=factory,
        )


@dataclass(frozen=True)
class RegisteredMaterializedAsset:
    """One canonical materialized resource identity in a catalog."""

    family: str
    parameters: Parameters
    factory: Factory

    @property
    def entry(self) -> str:
        """Return the public factory's qualified import name."""

        return _entry(self.factory)

    def build(self) -> MaterializedAsset:
        """Construct the resource without opening its dataset or provider."""

        return self.factory(**dict(self.parameters))

    def status(self) -> MaterializationStatus:
        """Return the resource's raw AnyDataset materialization status."""

        status = self.build().status()
        if not isinstance(status, MaterializationStatus):
            raise TypeError(
                f"registered asset {self.entry} status() must return MaterializationStatus."
            )
        return status


@dataclass(frozen=True)
class MaterializedAssetCatalog:
    """Immutable, declaration-ordered catalog of atomic workspace resources."""

    _assets: tuple[RegisteredMaterializedAsset, ...]

    @classmethod
    def assemble(
        cls,
        declarations: Sequence[MaterializedAssetDeclaration],
    ) -> MaterializedAssetCatalog:
        """Assemble declarations while enforcing family and identity invariants."""

        assets: list[RegisteredMaterializedAsset] = []
        identities: set[tuple[str, str]] = set()
        schemas: dict[str, tuple[str, ...]] = {}
        for declaration in declarations:
            if not isinstance(declaration, MaterializedAssetDeclaration):
                raise TypeError(
                    "materialized asset catalog declarations must use MaterializedAssetDeclaration."
                )
            expected = schemas.get(declaration.family)
            for parameters in declaration.variants:
                names = tuple(name for name, _value in parameters)
                if expected is None:
                    expected = names
                elif names != expected:
                    raise ValueError(
                        f"asset family {declaration.family!r} variants must use exactly "
                        f"the parameters {expected!r}."
                    )
                identity = (declaration.family, _identity(parameters))
                if identity in identities:
                    raise ValueError(
                        f"duplicate asset instance {declaration.family!r} with "
                        f"parameters {dict(parameters)!r}."
                    )
                identities.add(identity)
                assets.append(
                    RegisteredMaterializedAsset(
                        family=declaration.family,
                        parameters=parameters,
                        factory=declaration.factory,
                    )
                )
            if expected is None:
                raise ValueError(f"asset family {declaration.family!r} must declare variants.")
            schemas[declaration.family] = expected
        return cls(tuple(assets))

    def assets(self) -> tuple[RegisteredMaterializedAsset, ...]:
        """Return registrations in immutable declaration order."""

        return self._assets


@cache
def builtin_materialized_asset_catalog() -> MaterializedAssetCatalog:
    """Assemble the complete builtin catalog independently of prior imports."""

    from zhuyin.datasets.wmt19.translation import MATERIALIZED_ASSETS as translations
    from zhuyin.datasets.wmt19.translation_speech import (
        MATERIALIZED_ASSETS as translation_speech,
    )

    return MaterializedAssetCatalog.assemble((*translations, *translation_speech))


def _family(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid asset family: {value!r}.")
    segments = value.split("/")
    if any(re.fullmatch(r"[a-z0-9][a-z0-9_-]*", segment) is None for segment in segments):
        raise ValueError(f"invalid asset family: {value!r}.")
    return value


def _signature(factory: Factory) -> inspect.Signature:
    if not callable(factory):
        raise TypeError(f"asset factory must be callable, got {type(factory).__name__}.")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError) as error:
        raise TypeError(f"asset factory {_entry(factory)} must expose a signature.") from error
    if any(
        parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        for parameter in signature.parameters.values()
    ):
        raise TypeError(f"asset factory {_entry(factory)} must declare finite parameters.")
    return signature


def _parameters(
    values: Mapping[str, Parameter],
    *,
    signature: inspect.Signature,
    entry: str,
) -> Parameters:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("asset variant parameters must be a non-empty mapping.")
    for name, value in values.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError(f"invalid asset parameter name: {name!r}.")
        if type(value) not in {str, int, float, bool, type(None)}:
            raise TypeError(
                f"asset parameter {name!r} must be a JSON scalar, got {type(value).__name__}."
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"asset parameter {name!r} must be finite.")
    try:
        bound = signature.bind(**dict(values))
    except TypeError as error:
        raise TypeError(
            f"asset parameters for {entry} do not match its public entrance: {error}"
        ) from error
    return tuple(
        (name, bound.arguments[name]) for name in signature.parameters if name in bound.arguments
    )


def _identity(parameters: Parameters) -> str:
    return json.dumps(
        dict(parameters),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def _entry(factory: Factory) -> str:
    module = getattr(factory, "__module__", type(factory).__module__)
    name = getattr(factory, "__qualname__", type(factory).__qualname__)
    return f"{module}.{name}"


__all__ = [
    "MaterializedAsset",
    "MaterializedAssetCatalog",
    "MaterializedAssetDeclaration",
    "Parameter",
    "RegisteredMaterializedAsset",
    "builtin_materialized_asset_catalog",
]
