"""Experiment and scoring configuration."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import math
import tomllib

from paper_quality.data.schema import CITATION_FUNCTIONS


@dataclass(frozen=True)
class ProtocolConfig:
    training_years: tuple[int, int]
    calibration_years: tuple[int, int]
    test_years: tuple[int, int]
    evaluation_as_of: date
    outcome_horizon_days: int
    minimum_cohort_size: int

    def __post_init__(self) -> None:
        ranges = (self.training_years, self.calibration_years, self.test_years)
        for first, last in ranges:
            if not 1 <= first <= last <= 9999:
                raise ValueError("Publication year ranges must be valid and increasing")
        if not (self.training_years[1] < self.calibration_years[0] and
                self.calibration_years[1] < self.test_years[0]):
            raise ValueError("Training, calibration and test years must be disjoint and ordered")
        if self.evaluation_as_of.year <= self.test_years[1]:
            raise ValueError("Evaluation date must follow the final test publication year")
        if self.outcome_horizon_days <= 0 or self.minimum_cohort_size < 2:
            raise ValueError("Outcome horizon must be positive and cohorts need at least two papers")


@dataclass(frozen=True)
class ModelConfig:
    checkpoints_days: tuple[int, ...]
    recency_half_life_years: float
    max_pairs_per_cohort: int
    seed: int

    def __post_init__(self) -> None:
        days = self.checkpoints_days
        if not days or days[0] != 0 or tuple(sorted(set(days))) != days:
            raise ValueError("Checkpoints must start at 0 and increase strictly")
        if any(type(day) is not int for day in days):
            raise ValueError("Checkpoints must be whole days")
        if not math.isfinite(self.recency_half_life_years) or self.recency_half_life_years <= 0:
            raise ValueError("Recency half-life must be finite and positive")
        if self.max_pairs_per_cohort < 1 or self.seed < 0:
            raise ValueError("Pair sample cap must be positive and seed must be nonnegative")


@dataclass(frozen=True)
class UncertaintyConfig:
    interval_coverage: float
    max_interval_width: float
    minimum_calibration_per_field: int
    minimum_abstract_words: int

    def __post_init__(self) -> None:
        if not 0 < self.interval_coverage < 1 or not 0 < self.max_interval_width <= 1:
            raise ValueError("Coverage must be in (0, 1) and maximum interval width in (0, 1]")
        if self.minimum_calibration_per_field < 1 or self.minimum_abstract_words < 1:
            raise ValueError("Calibration and abstract support thresholds must be positive")


@dataclass(frozen=True)
class Config:
    protocol: ProtocolConfig
    model: ModelConfig
    uncertainty: UncertaintyConfig
    citation_weights: dict[str, float]

    def __post_init__(self) -> None:
        if self.model.checkpoints_days[-1] >= self.protocol.outcome_horizon_days:
            raise ValueError("All feature checkpoints must precede the outcome horizon")
        if set(self.citation_weights) != CITATION_FUNCTIONS:
            raise ValueError("Specify one citation weight for every citation function")
        if any(not math.isfinite(w) or w < 0 for w in self.citation_weights.values()):
            raise ValueError("Citation weights must be finite and nonnegative")


def load_config(path: str | Path) -> Config:
    with Path(path).open("rb") as file:
        raw = tomllib.load(file)
    protocol = raw["protocol"]
    for key in ("training_years", "calibration_years", "test_years"):
        protocol[key] = tuple(protocol[key])
    model = raw["model"]
    model["checkpoints_days"] = tuple(model["checkpoints_days"])
    return Config(
        ProtocolConfig(**protocol),
        ModelConfig(**model),
        UncertaintyConfig(**raw["uncertainty"]),
        raw["citation_weights"],
    )
