"""A model with preset answers, for tests only."""

from collections.abc import Mapping, Sequence

from decision_guardrails.models.base import Question, State


class FakeModel:
    name = "fake"

    def __init__(
        self,
        answers: Mapping[str, float] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._answers = answers
        self._error = error
        self.calls: list[tuple[State, tuple[Question, ...]]] = []

    def ask(self, state: State, questions: Sequence[Question]) -> Mapping[str, float]:
        """Return the preset answers exactly, or 0.0 for every question if none were given."""
        self.calls.append((state, tuple(questions)))
        if self._error is not None:
            raise self._error
        if self._answers is None:
            return {question.id: 0.0 for question in questions}
        return self._answers
