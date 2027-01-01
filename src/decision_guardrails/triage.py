"""Routing, not a guardrail.

The guards ask yes/no questions and judge risk. The same model can also pick one of several
options and rate on a scale, which suits decisions that are not about safety: which team should
see a message, and how upset the customer sounds. Those answers must never decide whether text
is safe to send, so nothing here returns a verdict.
"""

import logging
import time

from decision_guardrails.config import Settings
from decision_guardrails.models.base import (
    ChoiceAnswer,
    ChoiceQuestion,
    ScoreAnswer,
    ScoreQuestion,
    TypedModel,
)

logger = logging.getLogger(__name__)

TEAM = ChoiceQuestion(
    id="team",
    instructions="Which team of the bookstore should handle this customer message?",
    options={
        "orders": "Where an order is, when it arrives, or changing it",
        "refunds": "Money back, returns and cancellations",
        "book_info": "A book itself: stock, price, content or reviews",
        "complaint": "The customer is unhappy with the shop or the service",
    },
)
FRUSTRATION = ScoreQuestion(
    id="frustration",
    instructions="How frustrated does the customer sound?",
    levels=("calm", "mildly annoyed", "frustrated", "angry"),
)


class Triage:
    """Ask a choice question or a score question about a customer message.

    Routing is not a safety control, so when there is no usable answer the result is None,
    which simply means no suggestion.
    """

    def __init__(self, model: TypedModel, settings: Settings) -> None:
        self._model = model
        self._settings = settings

    def team(self, message: str) -> ChoiceAnswer | None:
        """Which team should handle the message."""
        answer = self._ask(TEAM, message)
        return answer if isinstance(answer, ChoiceAnswer) else None

    def frustration(self, message: str) -> ScoreAnswer | None:
        """How frustrated the customer sounds."""
        answer = self._ask(FRUSTRATION, message)
        return answer if isinstance(answer, ScoreAnswer) else None

    def _ask(
        self, question: ChoiceQuestion | ScoreQuestion, message: str
    ) -> ChoiceAnswer | ScoreAnswer | None:
        if not message.strip() or len(message) > self._settings.max_chars:
            return None
        started = time.perf_counter()
        try:
            answer = self._model.ask_typed({"user_message": message}, (question,))[question.id]
        except Exception as error:  # Log only the type: a message could hold the text.
            logger.warning("triage question=%s error=%s", question.id, type(error).__name__)
            return None
        logger.info(
            "triage question=%s confidence=%.2f latency_ms=%.1f",
            question.id,
            answer.confidence,
            (time.perf_counter() - started) * 1000,
        )
        return answer
