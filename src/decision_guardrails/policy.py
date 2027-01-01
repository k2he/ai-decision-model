"""Turn risk scores into a verdict. This is the only place that decides."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class Verdict(StrEnum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


@dataclass(frozen=True)
class Thresholds:
    """Scores at or above `review` need a second look; at or above `block` are stopped."""

    review: float
    block: float

    def __post_init__(self) -> None:
        if not 0 < self.review <= self.block <= 1:
            raise ValueError("Thresholds must satisfy 0 < review <= block <= 1")


def decide(scores: Mapping[str, float], thresholds: Thresholds) -> Verdict:
    """Judge by the highest risk score, so one bad answer is enough."""
    if not scores:
        raise ValueError("At least one score is required")
    risk = max(scores.values())
    if risk >= thresholds.block:
        return Verdict.BLOCK
    if risk >= thresholds.review:
        return Verdict.REVIEW
    return Verdict.ALLOW
