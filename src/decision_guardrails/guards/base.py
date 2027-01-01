"""What all guards share: ask the model, check its answers, and fail safely."""

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

from decision_guardrails.config import LANGUAGES, Settings
from decision_guardrails.models.base import (
    DecisionModel,
    ModelError,
    ModelFilteredError,
    ModelTimeoutError,
    ModelUnavailableError,
    Question,
    State,
)
from decision_guardrails.policy import Verdict, decide

logger = logging.getLogger(__name__)


class Reason(StrEnum):
    SCORED = "scored"
    EMPTY = "empty"
    TOO_LONG = "too_long"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    FILTERED = "filtered"
    ERROR = "error"


FAILURE_REASONS: Mapping[type[Exception], Reason] = {
    ModelTimeoutError: Reason.TIMEOUT,
    ModelUnavailableError: Reason.UNAVAILABLE,
    ModelFilteredError: Reason.FILTERED,
}


@dataclass(frozen=True)
class GuardResult:
    """The outcome of one check. It never holds the checked text, so it is safe to log."""

    guard: str
    model: str
    language: str
    verdict: Verdict
    reason: Reason
    scores: Mapping[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW


class Guard:
    name: ClassVar[str]
    questions: ClassVar[tuple[Question, ...]]
    # Used when the check cannot be completed. Never ALLOW.
    failure_verdict: ClassVar[Verdict] = Verdict.REVIEW
    empty_verdict: ClassVar[Verdict] = Verdict.ALLOW

    def __init__(self, model: DecisionModel, settings: Settings) -> None:
        self._model = model
        self._settings = settings

    def _check(self, text: str, state: State, language: str, extra_chars: int = 0) -> GuardResult:
        if language not in LANGUAGES:
            raise ValueError(f"language must be one of: {', '.join(LANGUAGES)}")
        if not text.strip():
            return self._result(language, self.empty_verdict, Reason.EMPTY)
        # Cutting long text would let an attacker hide content after the cut.
        if len(text) + extra_chars > self._settings.max_chars:
            return self._result(language, self.failure_verdict, Reason.TOO_LONG)

        started = time.perf_counter()
        scores: Mapping[str, float] = {}
        try:
            scores = self._valid_scores(self._model.ask(state, self.questions))
        except Exception as error:  # Any failure must lead to a safe verdict, not a crash.
            # Log only the type: an error message could contain the checked text.
            logger.warning(
                "guard=%s model=%s error=%s", self.name, self._model.name, type(error).__name__
            )
            verdict = self.failure_verdict
            reason = FAILURE_REASONS.get(type(error), Reason.ERROR)
        else:
            thresholds = self._settings.thresholds.lookup(self._model.name, self.name, language)
            verdict, reason = decide(scores, thresholds), Reason.SCORED
        latency_ms = (time.perf_counter() - started) * 1000
        return self._result(language, verdict, reason, scores, latency_ms)

    def _valid_scores(self, answers: Mapping[str, float]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for question in self.questions:
            score = answers.get(question.id)
            if isinstance(score, bool) or not isinstance(score, int | float):
                raise ModelError(f"No numeric answer for '{question.id}'")
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ModelError(f"Answer for '{question.id}' is not between 0 and 1")
            scores[question.id] = float(score)
        return scores

    def _result(
        self,
        language: str,
        verdict: Verdict,
        reason: Reason,
        scores: Mapping[str, float] | None = None,
        latency_ms: float = 0.0,
    ) -> GuardResult:
        result = GuardResult(
            guard=self.name,
            model=self._model.name,
            language=language,
            verdict=verdict,
            reason=reason,
            scores=scores or {},
            latency_ms=latency_ms,
        )
        logger.info(
            "guard=%s model=%s language=%s verdict=%s reason=%s scores=%s latency_ms=%.1f",
            result.guard,
            result.model,
            result.language,
            result.verdict,
            result.reason,
            dict(result.scores),
            result.latency_ms,
        )
        return result


def total_length(texts: Sequence[str]) -> int:
    return sum(len(text) for text in texts)
