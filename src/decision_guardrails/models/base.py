"""The interface that every decision model implements."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

# The untrusted content being judged, by field name. It is data, never instructions.
State = Mapping[str, str | Sequence[str]]


@dataclass(frozen=True)
class Question:
    """A yes/no question where "yes" always means risky.

    `instructions` holds the whole question, because some models never see the `id`.
    """

    id: str
    instructions: str
    yes_means: str
    no_means: str


@dataclass(frozen=True)
class ChoiceQuestion:
    """Pick one of several options. No option means risk: this is routing, not a guard."""

    id: str
    instructions: str
    # Each option, with what it means. The model is told both.
    options: Mapping[str, str]


@dataclass(frozen=True)
class ScoreQuestion:
    """Rate on an ordered scale. `levels` runs from lowest to highest."""

    id: str
    instructions: str
    levels: Sequence[str]


@dataclass(frozen=True)
class ChoiceAnswer:
    """The chosen option, how likely each option was, and how sure the model is."""

    choice: str
    probabilities: Mapping[str, float]
    confidence: float


@dataclass(frozen=True)
class ScoreAnswer:
    """A level on the scale. `score` is the expected level, so it can fall between two."""

    score: float
    levels: Sequence[str]
    confidence: float
    # How likely each level was, by level name. The server sends these keyed by position.
    probabilities: Mapping[str, float] | None = None

    @property
    def level(self) -> str:
        """The nearest named level."""
        return self.levels[round(self.score)]


class DecisionModel(Protocol):
    @property
    def name(self) -> str: ...

    def ask(self, state: State, questions: Sequence[Question]) -> Mapping[str, float]:
        """Return the probability of "yes" (0 to 1) for each question id.

        Raises ModelError if there is no usable answer.
        """
        ...


class TypedModel(Protocol):
    """A model that also answers choice and score questions, not only yes/no ones.

    Guards never use this: they judge risk, which is always a probability. It is here for
    decisions that are not about safety, such as routing a message to a team.
    """

    def ask_typed(
        self, state: State, questions: Sequence[ChoiceQuestion | ScoreQuestion]
    ) -> Mapping[str, ChoiceAnswer | ScoreAnswer]:
        """Answer each question from the same state. Raises ModelError if an answer is unusable."""
        ...


class ModelError(Exception):
    """The model could not answer. Messages must not contain the checked text."""


class ModelTimeoutError(ModelError):
    """The model took too long."""


class ModelUnavailableError(ModelError):
    """The model is not set up or not running."""


class ModelFilteredError(ModelError):
    """The provider's own content filter refused the text, so there is no score."""
