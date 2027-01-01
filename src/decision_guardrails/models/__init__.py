"""Decision models behind one small interface."""

from decision_guardrails.config import Settings
from decision_guardrails.models.base import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionModel,
    ModelError,
    ModelFilteredError,
    ModelTimeoutError,
    ModelUnavailableError,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    State,
    TypedModel,
)
from decision_guardrails.models.fake import FakeModel
from decision_guardrails.models.gemini import GeminiModel
from decision_guardrails.models.keyword import KeywordModel
from decision_guardrails.models.recorder import Exchange, Recorder
from decision_guardrails.models.strands import StrandsModel

__all__ = [
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionModel",
    "Exchange",
    "FakeModel",
    "GeminiModel",
    "KeywordModel",
    "ModelError",
    "ModelFilteredError",
    "ModelTimeoutError",
    "ModelUnavailableError",
    "Question",
    "Recorder",
    "ScoreAnswer",
    "ScoreQuestion",
    "State",
    "StrandsModel",
    "TypedModel",
    "build_model",
]


def build_model(settings: Settings, recorder: Recorder | None = None) -> DecisionModel:
    """Create the model chosen in the settings.

    A recorder keeps what is sent and received. The keyword check sends nothing.

    FakeModel is left out on purpose: it approves everything by default, so a configuration
    mistake must not be able to select it.
    """
    match settings.model_name:
        case "strands":
            return StrandsModel(settings.strands_url, settings.timeout_seconds, recorder=recorder)
        case "gemini":
            return GeminiModel(settings.gemini_api_key, settings.timeout_seconds, recorder=recorder)
        case "keyword":
            return KeywordModel()
        case name:
            raise ValueError(f"Unknown model: {name}")
