"""Strands Decider, through its local HTTP server. See STRANDS_DECIDER_SETUP.md."""

import math
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from decision_guardrails.models.base import (
    ChoiceAnswer,
    ChoiceQuestion,
    ModelError,
    ModelTimeoutError,
    ModelUnavailableError,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    State,
)
from decision_guardrails.models.recorder import Recorder

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class StrandsModel:
    name = "strands"

    def __init__(
        self,
        url: str,
        timeout_seconds: float,
        *,
        transport: httpx.BaseTransport | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        is_local = _check_url(url)
        self._client = httpx.Client(
            base_url=url,
            timeout=timeout_seconds,
            transport=transport,
            # Keep local traffic away from any proxy set in the environment.
            trust_env=not is_local,
            event_hooks=recorder.hooks() if recorder else None,
        )

    def ask(self, state: State, questions: Sequence[Question]) -> Mapping[str, float]:
        asked = {
            question.id: {
                "type": "noul",
                "instructions": question.instructions,
                "criteria": {"true": question.yes_means, "false": question.no_means},
            }
            for question in questions
        }
        answers = self._post(state, asked)
        try:
            return {question.id: answers[question.id]["noul"] for question in questions}
        except (KeyError, TypeError):
            raise ModelError("Strands Decider returned an unexpected response") from None

    def ask_typed(
        self, state: State, questions: Sequence[ChoiceQuestion | ScoreQuestion]
    ) -> Mapping[str, ChoiceAnswer | ScoreAnswer]:
        """Answer choice and score questions. Guards do not use this: see TypedModel."""
        answers = self._post(state, {question.id: _asked(question) for question in questions})
        try:
            return {question.id: _answer(question, answers[question.id]) for question in questions}
        except (KeyError, TypeError, IndexError):
            raise ModelError("Strands Decider returned an unexpected response") from None

    def _post(self, state: State, questions: Mapping[str, object]) -> Mapping[str, Any]:
        """Send one request and return its answers. One question type or several."""
        body = {"state": state, "questions": questions}
        # Errors are raised "from None" because the originals can hold the checked text.
        try:
            response = self._client.post("/v1/systemone", json=body)
        except httpx.TimeoutException:
            raise ModelTimeoutError("Strands Decider took too long") from None
        except httpx.ConnectError:
            raise ModelUnavailableError("Strands Decider server is not running") from None
        except httpx.HTTPError as error:
            raise ModelError(f"Strands Decider request failed: {type(error).__name__}") from None
        if response.status_code != 200:
            raise ModelError(f"Strands Decider returned HTTP {response.status_code}")
        try:
            return response.json()["answers"]
        except (ValueError, KeyError, TypeError):
            raise ModelError("Strands Decider returned an unexpected response") from None


def _asked(question: ChoiceQuestion | ScoreQuestion) -> dict[str, object]:
    """One question in the form the server expects. Score levels go lowest first."""
    if isinstance(question, ChoiceQuestion):
        criteria: object = dict(question.options)
    else:
        criteria = list(question.levels)
    return {
        "type": "choice" if isinstance(question, ChoiceQuestion) else "score",
        "instructions": question.instructions,
        "criteria": criteria,
    }


def _answer(
    question: ChoiceQuestion | ScoreQuestion, answer: Mapping[str, Any]
) -> ChoiceAnswer | ScoreAnswer:
    confidence = _fraction(answer["confidence"], "confidence")
    if isinstance(question, ChoiceQuestion):
        if answer["choice"] not in question.options:
            raise ModelError("Strands Decider chose an option that was not offered")
        probabilities = {
            option: _fraction(answer["probabilities"][option], "probability")
            for option in question.options
        }
        return ChoiceAnswer(answer["choice"], probabilities, confidence)
    score = answer["score"]
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise ModelError("Strands Decider returned a score that is not a number")
    if not math.isfinite(score) or not 0 <= score <= len(question.levels) - 1:
        raise ModelError("Strands Decider returned a score outside the scale")
    return ScoreAnswer(
        float(score), tuple(question.levels), confidence, _by_level(question, answer)
    )


def _by_level(question: ScoreQuestion, answer: Mapping[str, Any]) -> dict[str, float] | None:
    """Name the per-level probabilities, which arrive keyed by position: {"0": 0.004, ...}.

    The levels that were sent name them, not the `legend` that comes back, so a legend that
    disagrees cannot rename a level.
    """
    given = answer.get("probabilities")
    if not isinstance(given, Mapping):
        return None
    probabilities = {}
    for position, level in enumerate(question.levels):
        if str(position) not in given:
            return None
        probabilities[level] = _fraction(given[str(position)], "probability")
    return probabilities


def _fraction(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelError(f"Strands Decider returned a {what} that is not a number")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ModelError(f"Strands Decider returned a {what} that is not between 0 and 1")
    return float(value)


def _check_url(url: str) -> bool:
    """Allow plain HTTP only on this machine. Returns whether the server is local."""
    parts = urlsplit(url)
    is_local = parts.hostname in LOOPBACK_HOSTS
    if parts.scheme != "https" and not (parts.scheme == "http" and is_local):
        raise ValueError("STRANDS_URL must use https, or http on this machine")
    if not parts.hostname:
        raise ValueError("STRANDS_URL must include a host")
    if parts.username or parts.password:
        raise ValueError("STRANDS_URL must not contain a user name or password")
    return is_local
