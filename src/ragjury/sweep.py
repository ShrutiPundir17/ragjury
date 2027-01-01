"""Expand a sweep file into the pipeline configs it describes.

A sweep names a base config and the settings to vary::

    name: stage-a-retrieval
    base: ../pipelines/baseline.yaml      # relative to the sweep file
    mode: one-at-a-time                    # or: grid
    vary:
      chunk_size: [256, 1024]
      top_k: [3, 10]

``one-at-a-time`` makes one config per listed value, each differing from the base in
that setting only, so every run isolates one change (an ablation). ``grid`` makes every
combination of the listed values (their Cartesian product). Values equal to the base's
are skipped, and so are configs equal to one already made, so no setting is run twice.

Each config is named after what changed, e.g. ``baseline+chunk_size=256``. Everything
here except `load_sweep` is pure.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.config import PipelineConfig, load_config
from ragjury.exceptions import ConfigError

SweepMode = Literal["one-at-a-time", "grid"]

_FIXED = frozenset({"name"})


class SweepSpec(BaseModel):
    """A sweep file's contents.

    Attributes:
        name: Label of the sweep.
        base: The base pipeline config file, relative to the sweep file.
        mode: ``one-at-a-time`` or ``grid``.
        vary: Values to try, by `PipelineConfig` field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    base: str = Field(min_length=1)
    mode: SweepMode = "one-at-a-time"
    vary: dict[str, list[Any]] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Sweep:
    """A loaded sweep: its spec, its base config and the configs to run, in order."""

    spec: SweepSpec
    base: PipelineConfig
    configs: tuple[PipelineConfig, ...]


def load_sweep(path: Path) -> Sweep:
    """Read a sweep file and expand it.

    Raises:
        ConfigError: If the file, its base config or any expanded config is invalid.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read sweep {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"sweep {path} must be a YAML mapping")
    try:
        spec = SweepSpec.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid sweep {path}:\n{exc}") from exc
    base = load_config((path.parent / spec.base).resolve())
    return Sweep(spec, base, tuple(expand(base, spec.vary, spec.mode)))


def expand(
    base: PipelineConfig, vary: Mapping[str, Sequence[Any]], mode: SweepMode
) -> list[PipelineConfig]:
    """The configs a sweep runs, in file order, without the base and without repeats.

    Raises:
        ConfigError: If a field is unknown or fixed, a list is empty, or a value is invalid.
    """
    fields = PipelineConfig.model_fields
    for key, values in vary.items():
        if key not in fields or key in _FIXED:
            raise ConfigError(f"cannot vary {key!r}; vary one of {sorted(set(fields) - _FIXED)}")
        if not values:
            raise ConfigError(f"{key!r} lists no values")
    if mode == "one-at-a-time":
        changes = [{key: value} for key, values in vary.items() for value in values]
    else:
        keys = list(vary)
        changes = [
            dict(zip(keys, combo, strict=True)) for combo in itertools.product(*vary.values())
        ]
    configs: list[PipelineConfig] = []
    seen = {base.config_hash()}
    for change in changes:
        config = _apply(base, change)
        digest = config.config_hash()
        if digest not in seen:
            seen.add(digest)
            configs.append(config)
    return configs


def _apply(base: PipelineConfig, change: Mapping[str, Any]) -> PipelineConfig:
    data = {**base.model_dump(), **change}
    differs = {key: value for key, value in change.items() if getattr(base, key) != value}
    data["name"] = base.name + "".join(f"+{key}={_short(value)}" for key, value in differs.items())
    try:
        return PipelineConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid sweep value {dict(change)}:\n{exc}") from exc


def _short(value: Any) -> str:
    """A value as it appears in a config name: model ids keep only their last part."""
    if value is None:
        return "none"
    text = str(value)
    return text.rsplit("/", 1)[-1] if "/" in text else text
