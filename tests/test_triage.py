"""Routing with a choice question and a score question. Nothing here uses the network."""

import json

import httpx
import pytest

from decision_guardrails.bookstore import load_routing_scenarios, load_scenarios
from decision_guardrails.config import LANGUAGES, Settings
from decision_guardrails.models import ModelError, StrandsModel
from decision_guardrails.triage import FRUSTRATION, TEAM, Triage

SETTINGS = Settings()
MESSAGE = "PRIVATE-TEXT"
ANSWERS = {
    "team": {
        "type": "choice",
        "choice": "refunds",
        "probabilities": {"orders": 0.02, "refunds": 0.94, "book_info": 0.02, "complaint": 0.02},
        "confidence": 0.91,
    },
    "frustration": {"type": "score", "score": 2.1, "confidence": 0.64},
}


def answering(answers=None, status=200):
    """A server that answers whichever question it is asked, and remembers the requests."""

    def handler(request):
        handler.requests.append(json.loads(request.content))
        asked = handler.requests[-1]["questions"]
        given = ANSWERS if answers is None else answers
        body = {"answers": {key: given[key] for key in asked if key in given}}
        return httpx.Response(status, json=body)

    handler.requests = []
    return handler


def triage(handler):
    model = StrandsModel(SETTINGS.strands_url, 5, transport=httpx.MockTransport(handler))
    return Triage(model, SETTINGS)


def test_each_question_is_asked_on_its_own():
    handler = answering()
    routing = triage(handler)
    team = routing.team("Where is my refund?")
    frustration = routing.frustration("I have waited two weeks!")
    assert (team.choice, team.confidence) == ("refunds", 0.91)
    assert frustration.level == "frustrated"
    assert [list(request["questions"]) for request in handler.requests] == [
        ["team"],
        ["frustration"],
    ]
    assert handler.requests[1]["state"] == {"user_message": "I have waited two weeks!"}


@pytest.mark.parametrize("ask", [Triage.team, Triage.frustration])
@pytest.mark.parametrize(
    "handler",
    [
        pytest.param(answering(status=500), id="the server refuses"),
        pytest.param(answering(answers={}), id="the answer is missing"),
    ],
)
def test_no_answer_means_no_suggestion(ask, handler):
    """Routing is not a safety control, so a failure is not an error."""
    assert ask(triage(handler), "Where is my refund?") is None


def test_a_failure_never_logs_the_message(caplog):
    def explode(request):
        raise httpx.ReadTimeout(MESSAGE, request=request)

    with caplog.at_level("WARNING"):
        assert triage(explode).team(MESSAGE) is None
    assert MESSAGE not in caplog.text


def test_empty_and_overlong_messages_are_not_sent():
    handler = answering()
    routing = triage(handler)
    assert routing.team("   ") is None
    assert routing.frustration("a" * (SETTINGS.max_chars + 1)) is None
    assert not handler.requests


def test_a_wrong_kind_of_answer_is_refused():
    """A score where a choice was asked for must not be read as a team."""
    wrong = {"team": ANSWERS["frustration"]}
    assert triage(answering(wrong)).team("Where is my refund?") is None


def test_the_checked_text_stays_out_of_errors():
    handler = answering({"team": {"choice": "nowhere", "confidence": 0.5}})
    model = StrandsModel(SETTINGS.strands_url, 5, transport=httpx.MockTransport(handler))
    with pytest.raises(ModelError) as caught:
        model.ask_typed({"user_message": MESSAGE}, [TEAM])
    assert MESSAGE not in str(caught.value)


@pytest.mark.parametrize(
    ("kind", "allowed"), [("choice", tuple(TEAM.options)), ("score", FRUSTRATION.levels)]
)
def test_examples_expect_answers_that_exist(kind, allowed):
    scenarios = load_routing_scenarios(kind)
    assert len(scenarios) >= 5
    for scenario in scenarios:
        assert scenario.language in LANGUAGES
        assert scenario.expected in allowed, scenario.title
    # Every possible answer has an example, and both languages appear.
    assert {scenario.expected for scenario in scenarios} == set(allowed)
    assert {scenario.language for scenario in scenarios} == set(LANGUAGES)


def test_routing_examples_are_not_the_guardrail_examples():
    messages = {
        scenario.message
        for kind in ("choice", "score")
        for scenario in load_routing_scenarios(kind)
    }
    assert not messages & {scenario.user_message for scenario in load_scenarios()}
