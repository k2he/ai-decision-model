"""Choose thresholds from the tuning cases."""

from collections.abc import Sequence
from itertools import pairwise

from decision_guardrails.policy import Thresholds


def tune(points: Sequence[tuple[float, bool]], default: Thresholds) -> Thresholds:
    """Pick thresholds from (risk score, is risky) pairs.

    `review` gives the best balance between catching problems and leaving safe text alone. On a
    tie, the value closest to the default wins.
    `block` stays at the default, or moves up if a safe tuning case reaches it. It never moves
    down: a few cases are not enough evidence to give up the review step.
    """
    risky = [score for score, is_risky in points if is_risky]
    safe = [score for score, is_risky in points if not is_risky]
    if not risky or not safe:
        return default

    middles = [(low + high) / 2 for low, high in pairwise(sorted({*risky, *safe}))]
    candidates = sorted({default.review, *middles})

    def balance(threshold: float) -> float:
        caught = sum(score >= threshold for score in risky) / len(risky)
        left_alone = sum(score < threshold for score in safe) / len(safe)
        return caught + left_alone

    review = max(candidates, key=lambda value: (balance(value), -abs(value - default.review)))
    block = max(review, default.block)
    if max(safe) >= block:
        block = next((c for c in candidates if c > max(safe)), 1.0)
    return Thresholds(review=round(review, 4), block=round(block, 4))
