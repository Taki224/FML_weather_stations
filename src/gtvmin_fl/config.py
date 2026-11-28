"""Configuration constants and defaults for GTVMin Federated Learning."""

from __future__ import annotations

from dataclasses import dataclass

# Meteorological predictor features.
# Dew-point temperature and Relative humidity are intentionally omitted
# because they are physically coupled to Air temperature via the Magnus
# relation, which would introduce near-trivial thermodynamic leakage.
FEATURES: list[str] = [
    "Cloud amount",
    "Gust speed",
    "Horizontal visibility",
    "Precipitation amount",
    "Precipitation intensity",
    "Present weather (auto)",
    "Pressure (msl)",
    "Snow depth",
    "Wind direction",
    "Wind speed",
]

TARGET: str = "Air temperature"

EARTH_RADIUS_KM: float = 6371.0
DEFAULT_CUTOFF_KM: float = 60.0
DEFAULT_EXP_SCALE_KM: float = 60.0
DEFAULT_K_NEIGHBORS: int = 3
DEFAULT_ALPHA: float = 100.0
DEFAULT_MAX_ITER: int = 50
DEFAULT_TOL: float = 1e-4
DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class SplitRatios:
    """Chronological train/validation/test split fractions."""

    train: float = 0.6
    val: float = 0.2
    test: float = 0.2

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        if self.train <= 0 or self.val <= 0 or self.test <= 0:
            raise ValueError("All split ratios must be strictly positive.")
