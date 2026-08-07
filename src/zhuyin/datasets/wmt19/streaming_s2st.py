"""Describe and load WMT19-derived bidirectional S2ST data.

The public :func:`source` entrance unifies three capabilities without taking
over training orchestration:

* :meth:`Source.access` reports whether a complete published store or sealed
  streaming snapshot is available.
* :meth:`Source.toy` returns a deterministic, schema-compatible map-style
  dataset for local model performance probes.
* :meth:`Source.generation` describes the workspace-owned producer command,
  resource requirements and supported device-placement recipes.

Generation descriptors never launch a process, select physical devices, manage
queues, or own training cursors. Existing :func:`waveform`, :func:`codec` and
:func:`stable` entrances remain compatible.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import auto
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from anydataset.dataset import MapStyleABC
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

from zhuyin._compat import StrEnum
from zhuyin.env import datasets_home

from . import translation_seed, wmt19

STREAMING_S2ST = "streaming_s2st"
SOURCE_IDENTITY_SCHEMA = "workspace-streaming-s2st-source-v1"
PRODUCER_PROFILE = "qwen3-moss-longcat-v1"
PRODUCER_ENTRYPOINT = "scripts.streaming_s2st.producer:main"
_STREAM_SEAL_SCHEMA = "speech-to-speech-stream-seal-v1"
_STREAM_FAILURE_SCHEMA = "speech-to-speech-stream-failure-v1"
_STREAM_SNAPSHOT_SCHEMA = "speech-to-speech-stream-snapshot-v2"
_TRANSLATION_REFERENCE_SCHEMA = "speech-to-speech-translation-references-v1"
_TRANSLATION_REFERENCE_FILE = "translation_references.jsonl"
_SUPPORTED_TOY_ROUTES = frozenset(
    {
        ("longcat", "longcat"),
        ("bicodec", "bicodec"),
        ("glm4", "bicodec"),
    }
)

_BASE_STORE = "base"


class Codec(StrEnum):
    """Codec views stored by the streaming-S2ST resource."""

    BICODEC = auto()
    LONGCAT = auto()
    DAC = auto()
    STABLE = auto()
    UNICODEC = auto()


class StableQuantizer(StrEnum):
    """Stable Codec posthoc quantizer views supported by this resource."""

    FSQ_1X46656_400BPS = "1x46656_400bps"
    FSQ_2X15625_700BPS = "2x15625_700bps"
    FSQ_4X729_1000BPS = "4x729_1000bps"

    @property
    def codebook_sizes(self) -> tuple[int, ...]:
        """Return the stored codebook contract for this quantizer."""

        return _STABLE_CODEBOOK_SIZES[self]


_STABLE_CODEBOOK_SIZES = {
    StableQuantizer.FSQ_1X46656_400BPS: (46_656,),
    StableQuantizer.FSQ_2X15625_700BPS: (15_625, 15_625),
    StableQuantizer.FSQ_4X729_1000BPS: (729, 729, 729, 729),
}
DEFAULT_STABLE_QUANTIZER = StableQuantizer.FSQ_1X46656_400BPS


class AccessState(StrEnum):
    """Typed availability state used by route planning."""

    READY = auto()
    MISSING = auto()
    INVALID = auto()


class AccessLayout(StrEnum):
    """Physical layout of a ready access route."""

    STORE = auto()
    STREAM = auto()


class AccessError(RuntimeError):
    """Base error raised when a probed access route cannot be used."""


class MissingAccessError(AccessError):
    """The requested published source is absent or incomplete."""


class InvalidAccessError(AccessError):
    """A ready-marked source violates its published identity or store contract."""


@dataclass(frozen=True)
class SourceIdentity:
    """Stable logical source identity independent of its physical root."""

    logical_id: str
    stream_id: str
    expected_samples: int | None


@dataclass(frozen=True)
class GenerationRequirement:
    """One generation-stage resource requirement.

    ``runtime`` names a capability family, not a host or concrete environment
    path. ``minimum_memory_gib=None`` means the source has not published a
    validated lower bound and the scheduler must not guess one.
    """

    stage: str
    devices: int
    runtime: str
    minimum_memory_gib: float | None = None

    def __post_init__(self) -> None:
        _name(self.stage, "generation stage")
        if type(self.devices) is not int or self.devices <= 0:
            raise ValueError("generation resource devices must be positive.")
        _name(self.runtime, "generation runtime")
        if self.minimum_memory_gib is not None and self.minimum_memory_gib <= 0:
            raise ValueError("minimum_memory_gib must be positive when set.")


@dataclass(frozen=True)
class PlacementRecipe:
    """Supported allocation using local indices within producer visibility."""

    name: str
    generation_devices: int
    minimum_training_devices: int
    stage_devices: Mapping[str, int]

    def __post_init__(self) -> None:
        _name(self.name, "placement recipe")
        if type(self.generation_devices) is not int or self.generation_devices <= 0:
            raise ValueError("placement generation_devices must be positive.")
        if (
            type(self.minimum_training_devices) is not int
            or self.minimum_training_devices <= 0
        ):
            raise ValueError("placement minimum_training_devices must be positive.")
        if not isinstance(self.stage_devices, Mapping) or not self.stage_devices:
            raise ValueError("placement stage_devices must be a non-empty mapping.")
        for stage, device in self.stage_devices.items():
            _name(stage, "placement stage")
            if (
                type(device) is not int
                or device < 0
                or device >= self.generation_devices
            ):
                raise ValueError(
                    "placement stage device must be a local generation-device index."
                )


@dataclass(frozen=True)
class View:
    """Deferred view over one immutable streaming-S2ST store snapshot."""

    _path: Path
    split: str

    def load(self) -> MapStyleABC:
        """Open the complete published view without a WMT19 selection."""

        return _store_dataset(self._path, split=self.split)


@dataclass(frozen=True)
class Access:
    """Result of a lightweight published-source probe."""

    source: Source
    state: AccessState
    layout: AccessLayout | None
    detail: str
    sample_count: int | None

    @property
    def root(self) -> Path:
        return self.source.root

    def require(self) -> Access:
        """Return this ready access or raise the matching typed error."""

        if self.state == AccessState.READY:
            return self
        if self.state == AccessState.MISSING:
            raise MissingAccessError(self.detail)
        raise InvalidAccessError(self.detail)

    def load(self) -> MapStyleABC:
        """Load a ready standard store as one logical training dataset.

        A sealed streaming layout remains owned by the downstream snapshot
        reader because its catalog, queue and cursor lifecycle are training
        concerns. For that layout, use ``root``, ``source.identity`` and the
        reported codecs to construct the downstream stream reader.
        """

        self.require()
        if self.layout != AccessLayout.STORE:
            raise RuntimeError(
                "sealed streaming access must be opened by the downstream "
                "snapshot reader; workspace only reports its stable identity."
            )
        output = _codec_dataset(
            self.source.codec,
            root=self.source.root,
            split=self.source.split,
        )
        if self.source.input_codec == self.source.codec:
            return output
        input_dataset = _codec_dataset(
            self.source.input_codec,
            root=self.source.root,
            split=self.source.split,
        )
        return _ComposedDataset(input_dataset, output)


@dataclass(frozen=True)
class Toy:
    """Deterministic schema-compatible toy entrance."""

    source: Source
    sample_count: int
    seed: int

    def load(self) -> MapStyleABC:
        """Construct the toy dataset without touching published stores."""

        return _ToyDataset(
            sample_count=self.sample_count,
            seed=self.seed,
            input_codec=self.source.input_codec,
            output_codec=self.source.codec,
        )


@dataclass(frozen=True)
class Generation:
    """Workspace-owned producer capability without process orchestration."""

    source: Source
    profile: str
    entrypoint: str
    command: tuple[str, ...]
    requirements: tuple[GenerationRequirement, ...]
    placement_recipes: tuple[PlacementRecipe, ...]
    available: bool
    unavailable_reason: str | None = None

    def resolve_expected_samples(self) -> int:
        """Resolve the selected 2N seed count without loading generation models."""

        return self.source.resolve_expected_samples()

    def environment(self, recipe: PlacementRecipe | str) -> Mapping[str, str]:
        """Return producer stage settings for one supported local placement.

        The mapping intentionally excludes ``CUDA_VISIBLE_DEVICES`` and the
        ``S2S_SYNTHESIS_*`` request fields. The downstream planner owns the
        physical device allocation and controller request respectively.
        """

        if not self.available:
            raise NotImplementedError(
                self.unavailable_reason or "generation profile is unavailable."
            )
        selected = _recipe(recipe, self.placement_recipes)
        devices = selected.stage_devices
        environment = {
            "WMT19_STREAMING_FILTER": self.source.filter.value,
            "WMT19_STREAMING_PAIR_OFFSET": str(self.source.pair_offset),
            "WMT19_STREAMING_SOURCE_TTS_DEVICE": _device(devices, "source_tts"),
            "WMT19_STREAMING_TRANSLATION_DEVICE": _device(devices, "translation"),
            "WMT19_STREAMING_TARGET_TTS_DEVICE": _device(devices, "target_tts"),
            "WMT19_STREAMING_CODEC_DEVICE": _device(devices, "codec"),
        }
        if self.source.pair_limit is not None:
            environment["WMT19_STREAMING_PAIR_LIMIT"] = str(self.source.pair_limit)
        return MappingProxyType(environment)


@dataclass(frozen=True)
class Source:
    """Unified WMT19 streaming-S2ST source capability."""

    root: Path
    split: str
    filter: wmt19.Filter
    pair_offset: int
    pair_limit: int | None
    input_codec: str
    codec: str
    toy_samples: int
    toy_seed: int
    expected_samples_override: int | None = None
    stream_id_override: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError("streaming source root must be a Path.")
        _name(self.split, "streaming source split")
        if type(self.pair_offset) is not int or self.pair_offset < 0:
            raise ValueError("streaming source pair_offset must be non-negative.")
        if self.pair_limit is not None and (
            type(self.pair_limit) is not int or self.pair_limit <= 0
        ):
            raise ValueError("streaming source pair_limit must be positive when set.")
        _name(self.input_codec, "streaming source input_codec")
        _name(self.codec, "streaming source codec")
        if (self.input_codec, self.codec) not in _SUPPORTED_TOY_ROUTES:
            available = ", ".join(
                f"{input_codec}->{output_codec}"
                for input_codec, output_codec in sorted(_SUPPORTED_TOY_ROUTES)
            )
            raise ValueError(
                "unsupported streaming S2ST codec route "
                f"{self.input_codec!r}->{self.codec!r}; available routes: {available}."
            )
        if type(self.toy_samples) is not int or self.toy_samples <= 0:
            raise ValueError("streaming source toy_samples must be positive.")
        if type(self.toy_seed) is not int or self.toy_seed < 0:
            raise ValueError("streaming source toy_seed must be non-negative.")
        if self.expected_samples_override is not None and (
            type(self.expected_samples_override) is not int
            or self.expected_samples_override <= 0
        ):
            raise ValueError("expected_samples override must be positive when set.")
        if self.stream_id_override is not None:
            _name(self.stream_id_override, "stream_id override")

    @property
    def identity(self) -> SourceIdentity:
        """Return the stable logical identity and currently known sample count."""

        digest = hashlib.sha256(_identity_bytes(self)).hexdigest()
        return SourceIdentity(
            logical_id=digest,
            stream_id=_stream_id(self, digest=digest),
            expected_samples=self.expected_samples,
        )

    @property
    def expected_samples(self) -> int | None:
        """Return a count known without materializing the WMT19 seed selection."""

        configured = self._configured_expected_samples()
        if configured is not None:
            return configured
        access = self.access()
        return access.sample_count if access.state == AccessState.READY else None

    def resolve_expected_samples(self) -> int:
        """Resolve the selected seed length through the CPU-side data entrance.

        This may construct or read the configured anydataset filter index. It
        never loads source-TTS, translation, target-TTS or codec models.
        """

        configured = self._configured_expected_samples()
        if configured is not None:
            return configured
        access = self.access()
        if access.state == AccessState.READY and access.sample_count is not None:
            return access.sample_count
        dataset = translation_seed.load(split=self.split, filter=self.filter)
        if len(dataset) % 2:
            raise ValueError("bidirectional translation seed count must be even.")
        available_pairs = max(0, len(dataset) // 2 - self.pair_offset)
        pair_count = (
            available_pairs
            if self.pair_limit is None
            else min(self.pair_limit, available_pairs)
        )
        expected = 2 * pair_count
        if expected <= 0:
            raise ValueError("selected translation seed dataset must not be empty.")
        return expected

    def access(self) -> Access:
        """Probe the published access route without silently falling back."""

        return _access(self)

    def toy(self) -> Toy:
        """Return the deterministic local performance-probe entrance."""

        return Toy(self, self.toy_samples, self.toy_seed)

    def generation(self) -> Generation:
        """Return the producer command and source-specific placement recipes."""

        recipe = PlacementRecipe(
            name="isolated_4",
            generation_devices=4,
            minimum_training_devices=1,
            stage_devices=MappingProxyType(
                {
                    "source_tts": 0,
                    "translation": 1,
                    "target_tts": 2,
                    "codec": 3,
                }
            ),
        )
        supported = self.input_codec == self.codec == "longcat"
        reason = None
        if not supported:
            reason = (
                "the workspace producer currently publishes the validated "
                "LongCat route only; GLM4/BiCodec requires independent codec "
                "runtimes before this generation profile can be enabled."
            )
        return Generation(
            source=self,
            profile=PRODUCER_PROFILE,
            entrypoint=PRODUCER_ENTRYPOINT,
            command=(str(_workspace_root() / "jobs/streaming_s2st/producer.sh"),),
            requirements=(
                GenerationRequirement("source_tts", 1, "qwen3-tts"),
                GenerationRequirement("translation", 1, "qwen3-transformers"),
                GenerationRequirement("target_tts", 1, "moss-tts-transformers5"),
                GenerationRequirement("codec", 1, "longcat"),
            ),
            placement_recipes=(recipe,),
            available=supported,
            unavailable_reason=reason,
        )

    def _configured_expected_samples(self) -> int | None:
        if self.expected_samples_override is not None:
            return self.expected_samples_override
        if self.pair_limit is not None:
            return 2 * self.pair_limit
        return None


class _ToyDataset(MapStyleABC):
    def __init__(
        self,
        *,
        sample_count: int,
        seed: int,
        input_codec: str,
        output_codec: str,
    ) -> None:
        self.sample_count = sample_count
        self.seed = seed
        self.input_codec = input_codec
        self.output_codec = output_codec

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> Sample:
        resolved = _index(index, len(self), "toy")
        value = self.seed + resolved
        source_lang, target_lang = (
            (Lang.ZH, Lang.EN) if resolved % 2 == 0 else (Lang.EN, Lang.ZH)
        )
        source_audio = _toy_output_audio(self.output_codec, value)
        if self.input_codec != self.output_codec:
            views = dict(source_audio.views)
            input_audio = _toy_input_audio(self.input_codec, value)
            overlap = set(views).intersection(input_audio.views)
            if overlap:
                raise ValueError("toy input/output codec views must not overlap.")
            views.update(input_audio.views)
            source_audio = AudioItem(views=views)
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"toy source {resolved}"},
                meta={
                    TextMeta.LANG: source_lang,
                    TextMeta.SOURCE_INDEX: resolved // 2,
                },
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"toy target {resolved}"},
                meta={
                    TextMeta.LANG: target_lang,
                    TextMeta.SOURCE_INDEX: resolved // 2,
                },
            ),
            (Role.SOURCE, Modality.AUDIO): source_audio,
            (Role.TARGET, Modality.AUDIO): _toy_output_audio(
                self.output_codec,
                value + 1,
            ),
        }

    def global_index(self, index: int) -> int:
        return _index(index, len(self), "toy")


class _ComposedDataset(MapStyleABC):
    def __init__(self, input_dataset: MapStyleABC, output_dataset: MapStyleABC) -> None:
        if len(input_dataset) != len(output_dataset):
            raise ValueError(
                "streaming input/output codec stores must have the same length: "
                f"{len(input_dataset)} != {len(output_dataset)}."
            )
        self.input_dataset = input_dataset
        self.output_dataset = output_dataset

    def __len__(self) -> int:
        return len(self.output_dataset)

    def __getitem__(self, index: int) -> Sample:
        input_sample = self.input_dataset[index]
        output_sample = self.output_dataset[index]
        for role in (Role.SOURCE, Role.TARGET):
            reference = (role, Modality.TEXT)
            if input_sample.get(reference) != output_sample.get(reference):
                raise ValueError(
                    "streaming input/output codec stores disagree on aligned text."
                )
        source_ref = (Role.SOURCE, Modality.AUDIO)
        input_audio = input_sample.get(source_ref)
        output_audio = output_sample.get(source_ref)
        if not isinstance(input_audio, AudioItem) or not isinstance(
            output_audio,
            AudioItem,
        ):
            raise TypeError("streaming composed stores must contain source audio.")
        overlap = set(input_audio.views).intersection(output_audio.views)
        if overlap:
            raise ValueError("streaming composed source audio views overlap.")
        result = dict(output_sample)
        result[source_ref] = AudioItem(
            views={**output_audio.views, **input_audio.views},
            meta={**output_audio.meta, **input_audio.meta},
        )
        return cast(Sample, result)


def source(
    *,
    root: str | PathLike[str] | None = None,
    split: str = wmt19.DEFAULT_SPLIT,
    filter: wmt19.Filter | str = wmt19.Filter.DEFAULT,
    pair_offset: int = 0,
    pair_limit: int | None = None,
    input_codec: str | None = None,
    codec: Codec | str = Codec.LONGCAT,
    toy_samples: int = 64,
    toy_seed: int = 0,
    expected_samples: int | None = None,
    stream_id: str | None = None,
) -> Source:
    """Build the unified source capability used by preflight route planning.

    ``pair_limit``, ``expected_samples`` and ``stream_id`` are explicit debug or
    recovery overrides. Production defaults leave the pair count unbounded and
    derive it from a ready access route or the filtered translation-seed index.
    """

    output_codec = Codec(codec).value if not isinstance(codec, str) else codec
    resolved_input = output_codec if input_codec is None else input_codec
    return Source(
        root=dataset_root(root).expanduser().resolve(),
        split=split,
        filter=wmt19.Filter(filter),
        pair_offset=pair_offset,
        pair_limit=pair_limit,
        input_codec=resolved_input,
        codec=output_codec,
        toy_samples=toy_samples,
        toy_seed=toy_seed,
        expected_samples_override=expected_samples,
        stream_id_override=stream_id,
    )


def waveform(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the synthesized source/target waveform view."""

    return View(dataset_root(root) / _BASE_STORE, split)


def codec(
    codec: Codec | str = Codec.LONGCAT,
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select one synthesized source/target codec view."""

    resolved = Codec(codec)
    return View(
        dataset_root(root) / _codec_store_dir(resolved, DEFAULT_STABLE_QUANTIZER),
        split,
    )


def stable(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> View:
    """Select one posthoc-quantized Stable Codec view."""

    return View(dataset_root(root) / _stable_store_dir(quantizer), split)


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the standard streaming-S2ST snapshot root."""

    if root is not None:
        return Path(root).expanduser()
    return datasets_home() / STREAMING_S2ST


def _access(source: Source) -> Access:
    stream = _stream_access(source)
    if stream is not None:
        return stream

    paths = tuple(
        dict.fromkeys(
            (
                _codec_path(source.root, source.input_codec),
                _codec_path(source.root, source.codec),
            )
        )
    )
    manifests: list[Any] = []
    missing: list[Path] = []
    for path in paths:
        if not path.is_dir() or not (path / ".ready").is_file():
            missing.append(path)
            continue
        try:
            from anydataset.store.reader import read_store_manifest

            manifest = read_store_manifest(path)
        except Exception as error:
            return Access(
                source,
                AccessState.INVALID,
                AccessLayout.STORE,
                f"ready streaming store is invalid at {path}: "
                f"{type(error).__name__}: {error}",
                None,
            )
        if manifest.split != source.split:
            return Access(
                source,
                AccessState.INVALID,
                AccessLayout.STORE,
                f"streaming store split mismatch at {path}: "
                f"{manifest.split!r} != {source.split!r}.",
                None,
            )
        manifests.append(manifest)
    if missing:
        locations = ", ".join(str(path) for path in missing)
        return Access(
            source,
            AccessState.MISSING,
            AccessLayout.STORE,
            f"streaming store is missing or incomplete: {locations}.",
            None,
        )
    counts = {manifest.sample_count for manifest in manifests}
    if len(counts) != 1:
        return Access(
            source,
            AccessState.INVALID,
            AccessLayout.STORE,
            "streaming input/output codec store sample counts do not match.",
            None,
        )
    sample_count = next(iter(counts))
    expected = source._configured_expected_samples()
    if expected is not None and sample_count != expected:
        return Access(
            source,
            AccessState.INVALID,
            AccessLayout.STORE,
            "streaming store sample count does not match the configured "
            f"expected_samples: {sample_count} != {expected}.",
            sample_count,
        )
    return Access(
        source,
        AccessState.READY,
        AccessLayout.STORE,
        f"ready streaming store contains {sample_count} samples.",
        sample_count,
    )


def _stream_access(source: Source) -> Access | None:
    path = source.root / "sealed.json"
    failure = source.root / "failed.json"
    snapshot_paths = tuple(
        sorted(
            snapshot
            for snapshot in (source.root / "snapshots").glob("*/snapshot.json")
            if not snapshot.parent.name.startswith(".")
        )
    )
    if failure.exists() and not path.exists():
        try:
            value = json.loads(failure.read_text(encoding="utf-8"))
            if not isinstance(value, Mapping):
                raise ValueError("stream failure must be a JSON object.")
            payload = cast(Mapping[str, object], value)
            if payload.get("schema") != _STREAM_FAILURE_SCHEMA:
                raise ValueError("stream failure schema is unsupported.")
            if payload.get("stream_id") != _stream_id(source):
                raise ValueError("stream failure belongs to another logical source.")
            if payload.get("codec") != source.codec:
                raise ValueError("stream failure output codec does not match.")
            actual_input = payload.get("input_codec", payload.get("codec"))
            if actual_input != source.input_codec:
                raise ValueError("stream failure input codec does not match.")
            expected = payload.get("expected_samples")
            if type(expected) is not int or expected <= 0:
                raise ValueError("stream failure expected_samples must be positive.")
            configured = source._configured_expected_samples()
            if configured is not None and expected != configured:
                raise ValueError("stream failure expected_samples does not match.")
            error = payload.get("error")
            if not isinstance(error, str) or not error:
                raise ValueError("stream failure error must be non-empty.")
            exit_code = payload.get("exit_code")
            if exit_code is not None and type(exit_code) is not int:
                raise ValueError("stream failure exit_code must be an integer.")
        except Exception as error:
            return Access(
                source,
                AccessState.INVALID,
                AccessLayout.STREAM,
                f"stream producer failure manifest is invalid at {failure}: "
                f"{type(error).__name__}: {error}",
                None,
            )
        return Access(
            source,
            AccessState.INVALID,
            AccessLayout.STREAM,
            f"streaming producer previously failed: {error}",
            None,
        )
    if not path.exists() and snapshot_paths:
        try:
            first = _json_mapping(snapshot_paths[0])
            expected = _positive_manifest_int(
                first,
                "expected_samples",
                snapshot_paths[0],
            )
            configured = source._configured_expected_samples()
            if configured is not None and expected != configured:
                raise ValueError(
                    "stream prefix expected_samples does not match the source."
                )
            published, _catalog, _membership = _validate_stream_snapshots(
                source,
                snapshot_paths,
                expected=expected,
            )
        except Exception as error:
            return Access(
                source,
                AccessState.INVALID,
                AccessLayout.STREAM,
                f"streaming prefix is invalid at {source.root}: "
                f"{type(error).__name__}: {error}",
                None,
            )
        return Access(
            source,
            AccessState.MISSING,
            AccessLayout.STREAM,
            f"streaming prefix is incomplete: {published} of {expected} samples.",
            published,
        )
    if not path.exists():
        return None
    if failure.exists():
        return Access(
            source,
            AccessState.INVALID,
            AccessLayout.STREAM,
            "sealed streaming access must not retain failed.json.",
            None,
        )
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ValueError("stream seal must be a JSON object.")
        payload = cast(Mapping[str, object], value)
        if payload.get("schema") != _STREAM_SEAL_SCHEMA:
            raise ValueError("stream seal schema is unsupported.")
        if payload.get("stream_id") != _stream_id(source):
            raise ValueError("stream seal stream_id does not match the logical source.")
        if payload.get("codec") != source.codec:
            raise ValueError("stream seal output codec does not match the logical source.")
        actual_input = payload.get("input_codec", payload.get("codec"))
        if actual_input != source.input_codec:
            raise ValueError("stream seal input codec does not match the logical source.")
        sample_count = payload.get("sample_count")
        expected_samples = payload.get("expected_samples")
        if type(sample_count) is not int or sample_count <= 0:
            raise ValueError("stream seal sample_count must be positive.")
        if type(expected_samples) is not int or expected_samples <= 0:
            raise ValueError("stream seal expected_samples must be positive.")
        if sample_count != expected_samples:
            raise ValueError("stream seal does not cover its expected sample count.")
        configured = source._configured_expected_samples()
        if configured is not None and sample_count != configured:
            raise ValueError(
                "stream seal sample_count does not match configured expected_samples."
            )
        published, catalog_sha256, membership = _validate_stream_snapshots(
            source,
            snapshot_paths,
            expected=expected_samples,
        )
        snapshot_count = payload.get("snapshot_count")
        if type(snapshot_count) is not int or snapshot_count <= 0:
            raise ValueError("stream seal snapshot_count must be positive.")
        if snapshot_count != len(snapshot_paths):
            raise ValueError("stream seal snapshot_count does not match the catalog.")
        if published != sample_count:
            raise ValueError("stream seal sample_count does not match the catalog.")
        if membership != set(range(expected_samples)):
            raise ValueError("sealed stream membership is not exactly 0..2N-1.")
        if payload.get("catalog_sha256") != catalog_sha256:
            raise ValueError("stream seal catalog_sha256 does not match the catalog.")
    except Exception as error:
        return Access(
            source,
            AccessState.INVALID,
            AccessLayout.STREAM,
            f"sealed streaming source is invalid at {path}: "
            f"{type(error).__name__}: {error}",
            None,
        )
    return Access(
        source,
        AccessState.READY,
        AccessLayout.STREAM,
        f"sealed streaming source contains {sample_count} samples.",
        sample_count,
    )


def _validate_stream_snapshots(
    source: Source,
    paths: tuple[Path, ...],
    *,
    expected: int,
) -> tuple[int, str, set[int]]:
    identities: list[dict[str, object]] = []
    membership: set[int] = set()
    seen_ids: set[str] = set()
    total = 0
    for expected_sequence, path in enumerate(paths):
        data = path.read_bytes()
        payload = _json_mapping_bytes(data, path)
        if payload.get("schema") != _STREAM_SNAPSHOT_SCHEMA:
            raise ValueError(f"stream snapshot schema is unsupported: {path}.")
        _stream_manifest_identity(source, payload, path, expected=expected)
        sequence = _nonnegative_manifest_int(payload, "sequence", path)
        if sequence != expected_sequence:
            raise ValueError("stream snapshot sequences must be contiguous from zero.")
        snapshot_id = _manifest_string(payload, "snapshot_id", path)
        if snapshot_id in seen_ids:
            raise ValueError("stream snapshot ids must be unique.")
        seen_ids.add(snapshot_id)
        raw_indices = payload.get("sample_indices")
        if not isinstance(raw_indices, list) or not raw_indices:
            raise ValueError(f"stream snapshot sample_indices are invalid: {path}.")
        indices: list[int] = []
        for value in raw_indices:
            if type(value) is not int or value < 0 or value >= expected:
                raise ValueError(f"stream snapshot sample index is invalid: {path}.")
            if value in indices or value in membership:
                raise ValueError("stream snapshots overlap sample membership.")
            indices.append(value)
        declared = _positive_manifest_int(payload, "sample_count", path)
        if declared != len(indices):
            raise ValueError(f"stream snapshot sample_count mismatch: {path}.")
        _validate_translation_references(payload, path, indices=tuple(indices))
        for codec_name in dict.fromkeys((source.input_codec, source.codec)):
            dataset = _codec_dataset(codec_name, root=path.parent, split=source.split)
            if len(dataset) != declared:
                raise ValueError(
                    f"stream snapshot codec store length mismatch: "
                    f"{path.parent / codec_name}."
                )
        membership.update(indices)
        total += declared
        if total > expected:
            raise ValueError("stream snapshots exceed expected_samples.")
        identities.append(
            {
                "sequence": sequence,
                "snapshot_id": snapshot_id,
                "manifest_sha256": hashlib.sha256(data).hexdigest(),
                "sample_count": declared,
            }
        )
    return total, _digest_json(identities), membership


def _validate_translation_references(
    payload: Mapping[str, object],
    path: Path,
    *,
    indices: tuple[int, ...],
) -> None:
    raw = payload.get("translation_references")
    if not isinstance(raw, Mapping):
        raise ValueError(f"stream translation reference descriptor is missing: {path}.")
    descriptor = cast(Mapping[str, object], raw)
    if descriptor.get("schema") != _TRANSLATION_REFERENCE_SCHEMA:
        raise ValueError(f"stream translation reference schema is invalid: {path}.")
    if descriptor.get("file") != _TRANSLATION_REFERENCE_FILE:
        raise ValueError(f"stream translation reference file is invalid: {path}.")
    expected_sha256 = _manifest_string(descriptor, "sha256", path)
    sidecar = path.parent / _TRANSLATION_REFERENCE_FILE
    data = sidecar.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"stream translation reference digest mismatch: {sidecar}.")
    lines = data.decode("utf-8").splitlines()
    if len(lines) != len(indices):
        raise ValueError(f"stream translation reference count mismatch: {sidecar}.")
    for line, expected_index in zip(lines, indices):
        value = json.loads(line)
        if not isinstance(value, Mapping):
            raise ValueError(f"stream translation reference is invalid: {sidecar}.")
        if value.get("sample_index") != expected_index:
            raise ValueError(f"stream translation reference index mismatch: {sidecar}.")
        text = value.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"stream translation reference text is invalid: {sidecar}.")


def _stream_manifest_identity(
    source: Source,
    payload: Mapping[str, object],
    path: Path,
    *,
    expected: int,
) -> None:
    if _manifest_string(payload, "stream_id", path) != _stream_id(source):
        raise ValueError(f"stream manifest belongs to another source: {path}.")
    if _positive_manifest_int(payload, "expected_samples", path) != expected:
        raise ValueError(f"stream manifest expected_samples mismatch: {path}.")
    if _manifest_string(payload, "codec", path) != source.codec:
        raise ValueError(f"stream manifest output codec mismatch: {path}.")
    actual_input = payload.get("input_codec", payload.get("codec"))
    if actual_input != source.input_codec:
        raise ValueError(f"stream manifest input codec mismatch: {path}.")


def _json_mapping(path: Path) -> Mapping[str, object]:
    return _json_mapping_bytes(path.read_bytes(), path)


def _json_mapping_bytes(data: bytes, path: Path) -> Mapping[str, object]:
    value = json.loads(data)
    if not isinstance(value, Mapping):
        raise ValueError(f"stream manifest must contain a JSON object: {path}.")
    return cast(Mapping[str, object], value)


def _manifest_string(
    payload: Mapping[str, object],
    name: str,
    path: Path,
) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"stream manifest {name} must be non-empty: {path}.")
    return value


def _positive_manifest_int(
    payload: Mapping[str, object],
    name: str,
    path: Path,
) -> int:
    value = payload.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"stream manifest {name} must be positive: {path}.")
    return value


def _nonnegative_manifest_int(
    payload: Mapping[str, object],
    name: str,
    path: Path,
) -> int:
    value = payload.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"stream manifest {name} must be non-negative: {path}.")
    return value


def _digest_json(value: object) -> str:
    data = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _codec_dataset(name: str, *, root: Path, split: str) -> MapStyleABC:
    return _store_dataset(_codec_path(root, name), split=split)


def _store_dataset(path: Path, *, split: str) -> MapStyleABC:
    from anydataset import AnyDataset

    return AnyDataset.from_store(path, split=split)


def _codec_path(root: Path, name: str) -> Path:
    return root / ("stable" if name == "stable_codec" else name)


def _codec_store_dir(
    codec: Codec,
    quantizer: StableQuantizer | str,
) -> str:
    if codec is Codec.STABLE:
        return _stable_store_dir(quantizer)
    return codec.value


def _stable_store_dir(
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> str:
    return f"stable-{StableQuantizer(quantizer).value}"


def _toy_output_audio(codec_name: str, value: int) -> AudioItem:
    import torch

    if codec_name == "longcat":
        sizes = (8192, 8100, 8100, 8100)
        columns = [
            torch.tensor(
                [(value + frame + codebook) % size for frame in range(4)],
                dtype=torch.long,
            )
            for codebook, size in enumerate(sizes)
        ]
        return AudioItem(views={AudioView.LONGCAT: torch.stack(columns, dim=1)})
    if codec_name == "bicodec":
        semantic = torch.tensor(
            [[(value + frame) % 8192] for frame in range(4)],
            dtype=torch.long,
        )
        global_codes = torch.tensor(
            [[(value + frame) % 4096] for frame in range(32)],
            dtype=torch.long,
        )
        return AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": semantic,
                    "global": global_codes,
                }
            }
        )
    raise AssertionError(f"unhandled toy output codec: {codec_name!r}.")


def _toy_input_audio(codec_name: str, value: int) -> AudioItem:
    import torch

    if codec_name == "glm4":
        return AudioItem(
            views={
                AudioView.GLM4: torch.tensor(
                    [[(value + frame) % 16_384] for frame in range(4)],
                    dtype=torch.long,
                )
            }
        )
    return _toy_output_audio(codec_name, value)


def _identity_bytes(source: Source) -> bytes:
    payload = {
        "schema": SOURCE_IDENTITY_SCHEMA,
        "dataset": "wmt19",
        "dataset_revision": wmt19.DEFAULT_DATASET_REVISION,
        "split": source.split,
        "filter": source.filter.value,
        "pair_offset": source.pair_offset,
        "pair_limit": source.pair_limit,
        "input_codec": source.input_codec,
        "codec": source.codec,
        "producer_profile": PRODUCER_PROFILE,
        "expected_samples_override": source.expected_samples_override,
    }
    return (
        json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _stream_id(source: Source, *, digest: str | None = None) -> str:
    if source.stream_id_override is not None:
        return source.stream_id_override
    value = hashlib.sha256(_identity_bytes(source)).hexdigest() if digest is None else digest
    return f"wmt19-s2st-{value[:20]}"


def _recipe(
    value: PlacementRecipe | str,
    recipes: tuple[PlacementRecipe, ...],
) -> PlacementRecipe:
    if isinstance(value, PlacementRecipe):
        if value not in recipes:
            raise ValueError(f"unsupported generation placement recipe: {value.name!r}.")
        return value
    _name(value, "placement recipe")
    for recipe in recipes:
        if recipe.name == value:
            return recipe
    available = ", ".join(recipe.name for recipe in recipes)
    raise ValueError(
        f"unsupported generation placement recipe {value!r}; "
        f"available recipes: {available}."
    )


def _device(devices: Mapping[str, int], stage: str) -> str:
    try:
        index = devices[stage]
    except KeyError as error:
        raise ValueError(f"placement recipe is missing stage {stage!r}.") from error
    return f"cuda:{index}"


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _index(index: int, length: int, name: str) -> int:
    if type(index) is not int:
        raise TypeError(f"{name} index must be an integer.")
    resolved = index + length if index < 0 else index
    if resolved < 0 or resolved >= length:
        raise IndexError(f"{name} index out of range.")
    return resolved


# Compatibility spelling for callers that adopted the earlier draft name.
ResourceRequirement = GenerationRequirement


__all__ = [
    "Access",
    "AccessError",
    "AccessLayout",
    "AccessState",
    "Codec",
    "DEFAULT_STABLE_QUANTIZER",
    "Generation",
    "GenerationRequirement",
    "InvalidAccessError",
    "MissingAccessError",
    "PRODUCER_ENTRYPOINT",
    "PRODUCER_PROFILE",
    "PlacementRecipe",
    "ResourceRequirement",
    "SOURCE_IDENTITY_SCHEMA",
    "STREAMING_S2ST",
    "Source",
    "SourceIdentity",
    "StableQuantizer",
    "Toy",
    "View",
    "codec",
    "dataset_root",
    "source",
    "stable",
    "waveform",
]
