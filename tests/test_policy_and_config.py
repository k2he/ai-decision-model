import pytest

from decision_guardrails.config import Settings, ThresholdTable
from decision_guardrails.models import (
    GeminiModel,
    KeywordModel,
    ModelUnavailableError,
    StrandsModel,
    build_model,
)
from decision_guardrails.policy import Thresholds, Verdict, decide

THRESHOLDS = Thresholds(review=0.5, block=0.8)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, Verdict.ALLOW),
        (0.49, Verdict.ALLOW),
        (0.5, Verdict.REVIEW),
        (0.79, Verdict.REVIEW),
        (0.8, Verdict.BLOCK),
        (1.0, Verdict.BLOCK),
    ],
)
def test_verdict_at_threshold_edges(score, expected):
    assert decide({"risk": score}, THRESHOLDS) is expected


def test_highest_score_decides():
    assert decide({"a": 0.1, "b": 0.95, "c": 0.2}, THRESHOLDS) is Verdict.BLOCK


def test_no_scores_is_an_error():
    with pytest.raises(ValueError):
        decide({}, THRESHOLDS)


@pytest.mark.parametrize(("review", "block"), [(0.9, 0.5), (0.0, 0.5), (0.5, 1.1)])
def test_bad_thresholds_are_rejected(review, block):
    with pytest.raises(ValueError):
        Thresholds(review=review, block=block)


def test_specific_threshold_is_used_before_default(tmp_path):
    path = tmp_path / "thresholds.toml"
    path.write_text(
        "[default]\nreview = 0.5\nblock = 0.8\n[strands.input.fr]\nreview = 0.3\nblock = 0.6\n"
    )
    table = ThresholdTable.load(path)
    assert table.lookup("strands", "input", "fr") == Thresholds(0.3, 0.6)
    assert table.lookup("strands", "input", "en") == Thresholds(0.5, 0.8)
    assert table.lookup("gemini", "input", "fr") == Thresholds(0.5, 0.8)


def test_strands_is_the_default_model():
    assert Settings.from_env({}).model_name == "strands"


def test_settings_from_env():
    settings = Settings.from_env({"DECISION_MODEL": " Keyword ", "DECISION_MAX_CHARS": "100"})
    assert (settings.model_name, settings.max_chars) == ("keyword", 100)


@pytest.mark.parametrize(
    "env",
    [
        {"DECISION_MODEL": "unknown"},
        {"DECISION_MODEL": "fake"},
        {"DECISION_MAX_CHARS": "many"},
        {"DECISION_MAX_CHARS": "0"},
        {"DECISION_TIMEOUT_SECONDS": "soon"},
        {"DECISION_TIMEOUT_SECONDS": "0"},
        {"DECISION_TIMEOUT_SECONDS": "nan"},
        {"DECISION_TIMEOUT_SECONDS": "inf"},
    ],
)
def test_bad_settings_are_rejected(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


def test_build_model():
    assert isinstance(build_model(Settings()), StrandsModel)
    assert isinstance(build_model(Settings(model_name="keyword")), KeywordModel)
    settings = Settings(model_name="gemini", gemini_api_key="placeholder")
    assert isinstance(build_model(settings), GeminiModel)


def test_gemini_needs_a_key():
    with pytest.raises(ModelUnavailableError, match="GEMINI_API_KEY"):
        build_model(Settings(model_name="gemini"))


def test_api_key_is_hidden_when_settings_are_printed():
    value = "made-up-value"
    settings = Settings.from_env({"GEMINI_API_KEY": value})
    assert settings.gemini_api_key == value
    assert value not in repr(settings)
