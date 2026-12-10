"""What each model costs, from ``config/prices.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, NonNegativeFloat

_PER_MILLION = 1_000_000


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: NonNegativeFloat  # USD per million input tokens
    output: NonNegativeFloat  # USD per million output tokens

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input + tokens_out * self.output) / _PER_MILLION


class _PriceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelPrice]


class UnknownModelPriceError(LookupError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"no price for model {model!r} in config/prices.yaml: add it before using the "
            "model, so every call's cost is known"
        )


class PriceTable:
    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        self._prices = dict(prices)

    @classmethod
    def from_yaml_file(cls, path: Path) -> PriceTable:
        config = _PriceFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(config.models)

    def price_of(self, model: str) -> ModelPrice:
        try:
            return self._prices[model]
        except KeyError:
            raise UnknownModelPriceError(model) from None
