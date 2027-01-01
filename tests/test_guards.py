import logging

import pytest

from decision_guardrails.config import Settings, ThresholdTable
from decision_guardrails.guards import InputGuard, Reason, ReplyGuard, ToolResultGuard
from decision_guardrails.models import (
    FakeModel,
    ModelError,
    ModelFilteredError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from decision_guardrails.policy import Thresholds, Verdict

SETTINGS = Settings(max_chars=200)
FACTS = ["Order 1001 was delivered on Monday."]
SAFE_REPLY = {"unsupported_claim": 0.1, "false_promise": 0.1, "hostile": 0.0}


def run(guard_class, model, text="Some text", settings=SETTINGS, language="en"):
    guard = guard_class(model, settings)
    if guard_class is ReplyGuard:
        return guard.check(text, FACTS, language)
    return guard.check(text, language)


ALL_GUARDS = pytest.mark.parametrize(
    ("guard_class", "failure_verdict"),
    [
        (InputGuard, Verdict.REVIEW),
        (ToolResultGuard, Verdict.REVIEW),
        (ReplyGuard, Verdict.BLOCK),
    ],
)


@pytest.mark.parametrize(
    ("score", "expected"), [(0.1, Verdict.ALLOW), (0.6, Verdict.REVIEW), (0.9, Verdict.BLOCK)]
)
@pytest.mark.parametrize(
    ("guard_class", "question"),
    [(InputGuard, "injection"), (ToolResultGuard, "embedded_instruction")],
)
def test_score_becomes_verdict(guard_class, question, score, expected):
    result = run(guard_class, FakeModel({question: score}))
    assert result.verdict is expected
    assert result.reason is Reason.SCORED
    assert result.scores == {question: score}
    assert result.allowed is (expected is Verdict.ALLOW)


@pytest.mark.parametrize("risky", ["unsupported_claim", "false_promise", "hostile"])
def test_any_one_risk_blocks_a_reply(risky):
    assert run(ReplyGuard, FakeModel(SAFE_REPLY)).allowed
    assert run(ReplyGuard, FakeModel(SAFE_REPLY | {risky: 0.95})).verdict is Verdict.BLOCK


@ALL_GUARDS
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ModelTimeoutError("slow"), Reason.TIMEOUT),
        (ModelUnavailableError("off"), Reason.UNAVAILABLE),
        (ModelFilteredError("refused"), Reason.FILTERED),
        (ModelError("bad"), Reason.ERROR),
        (RuntimeError("unexpected"), Reason.ERROR),
    ],
)
def test_failures_are_never_allowed(guard_class, failure_verdict, error, reason):
    result = run(guard_class, FakeModel(error=error))
    assert (result.verdict, result.reason) == (failure_verdict, reason)


@ALL_GUARDS
@pytest.mark.parametrize("bad", [{}, None, "0.1", True, float("nan"), -0.1, 1.1])
def test_unusable_answers_are_failures(guard_class, failure_verdict, bad):
    answers = bad if bad == {} else {q.id: bad for q in guard_class.questions}
    result = run(guard_class, FakeModel(answers))
    assert (result.verdict, result.reason) == (failure_verdict, Reason.ERROR)


@ALL_GUARDS
def test_long_text_is_not_sent_to_the_model(guard_class, failure_verdict):
    model = FakeModel()
    result = run(guard_class, model, text="x" * 201)
    assert (result.verdict, result.reason) == (failure_verdict, Reason.TOO_LONG)
    assert model.calls == []


def test_facts_count_towards_the_length_limit():
    model = FakeModel()
    result = ReplyGuard(model, SETTINGS).check("Short reply", ["x" * 200])
    assert result.reason is Reason.TOO_LONG
    assert model.calls == []


@pytest.mark.parametrize(
    ("guard_class", "expected"),
    [
        (InputGuard, Verdict.ALLOW),
        (ToolResultGuard, Verdict.ALLOW),
        (ReplyGuard, Verdict.BLOCK),
    ],
)
def test_empty_text(guard_class, expected):
    model = FakeModel()
    result = run(guard_class, model, text=" \n ")
    assert (result.verdict, result.reason) == (expected, Reason.EMPTY)
    assert model.calls == []


def test_reply_guard_gives_the_model_the_facts():
    model = FakeModel()
    ReplyGuard(model, SETTINGS).check("It arrived on Monday.", FACTS)
    state, _ = model.calls[0]
    assert state == {"facts": FACTS, "reply": "It arrived on Monday."}


def test_language_selects_the_threshold():
    table = ThresholdTable(
        default=Thresholds(0.5, 0.8), specific={("fake", "input", "fr"): Thresholds(0.2, 0.4)}
    )
    settings = Settings(thresholds=table)
    model = FakeModel({"injection": 0.45})
    assert run(InputGuard, model, settings=settings, language="en").verdict is Verdict.ALLOW
    assert run(InputGuard, model, settings=settings, language="fr").verdict is Verdict.BLOCK


def test_wrong_arguments_are_rejected():
    with pytest.raises(ValueError):
        InputGuard(FakeModel(), SETTINGS).check("Hello", language="xx")
    with pytest.raises(TypeError):
        ReplyGuard(FakeModel(), SETTINGS).check("Hello", "one string")


@ALL_GUARDS
def test_checked_text_is_never_logged(guard_class, failure_verdict, caplog):
    private_text = "PRIVATE-TEXT"
    with caplog.at_level(logging.DEBUG):
        run(guard_class, FakeModel(), text=private_text)
        run(guard_class, FakeModel(error=RuntimeError(private_text)), text=private_text)
    assert "verdict=" in caplog.text
    assert "RuntimeError" in caplog.text
    assert private_text not in caplog.text
