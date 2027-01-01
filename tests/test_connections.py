"""Both connections, tested with sample responses. Nothing here uses the network."""

import json

import httpx
import pytest

from decision_guardrails.config import Settings
from decision_guardrails.guards import InputGuard, Reason, ReplyGuard
from decision_guardrails.models import (
    ChoiceQuestion,
    GeminiModel,
    ModelError,
    ModelFilteredError,
    ModelTimeoutError,
    ModelUnavailableError,
    Question,
    Recorder,
    ScoreQuestion,
    StrandsModel,
)
from decision_guardrails.policy import Verdict

STATE = {"facts": ["Commande livrée."], "reply": "PRIVATE-TEXT"}
QUESTIONS = [
    Question("first", "Is it first?", "It is first.", "It is not first."),
    Question("second", "Is it second?", "It is second.", "It is not second."),
]
TYPED_QUESTIONS = [
    ChoiceQuestion(
        "team", "Who handles this?", {"orders": "Where an order is", "refunds": "Money back"}
    ),
    ScoreQuestion("mood", "How cross is the writer?", ("calm", "annoyed", "angry")),
]
GOOD = {
    "model": "sample",
    "answers": {"first": {"type": "noul", "noul": 0.9}, "second": {"type": "noul", "noul": 0.2}},
}


class Server:
    """Answers every request the same way and remembers what it received."""

    def __init__(self, status=200, body=None, text=None, error=None):
        self.requests = []
        self._reply = (status, body, text)
        self._error = error

    def __call__(self, request):
        self.requests.append(request)
        if self._error:
            raise self._error("PRIVATE-TEXT", request=request)
        status, body, text = self._reply
        if text is not None:
            return httpx.Response(status, text=text)
        return httpx.Response(status, json=body)


def strands(server, url="http://127.0.0.1:8000", recorder=None):
    return StrandsModel(url, 5, transport=httpx.MockTransport(server), recorder=recorder)


def gemini(server, recorder=None):
    transport = httpx.MockTransport(server)
    return GeminiModel("placeholder", 5, transport=transport, recorder=recorder)


BOTH = pytest.mark.parametrize("connect", [strands, gemini])


@BOTH
def test_scores_are_returned(connect):
    assert connect(Server(body=GOOD)).ask(STATE, QUESTIONS) == {"first": 0.9, "second": 0.2}


def test_strands_request():
    server = Server(body=GOOD)
    strands(server).ask(STATE, QUESTIONS[:1])
    request = server.requests[0]
    assert (request.method, str(request.url)) == ("POST", "http://127.0.0.1:8000/v1/systemone")
    assert json.loads(request.content) == {
        "state": STATE,
        "questions": {
            "first": {
                "type": "noul",
                "instructions": "Is it first?",
                "criteria": {"true": "It is first.", "false": "It is not first."},
            }
        },
    }


def test_strands_choice_and_score_request_and_answer():
    """Choice and score questions go in one request, with the answers the model card describes."""
    server = Server(
        body={
            "model": "sample",
            "answers": {
                "team": {
                    "type": "choice",
                    "choice": "refunds",
                    "probabilities": {"orders": 0.04, "refunds": 0.96},
                    "confidence": 0.92,
                },
                "mood": {"type": "score", "score": 1.6, "confidence": 0.55},
            },
        }
    )
    answers = strands(server).ask_typed(STATE, TYPED_QUESTIONS)
    assert json.loads(server.requests[0].content) == {
        "state": STATE,
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Who handles this?",
                "criteria": {"orders": "Where an order is", "refunds": "Money back"},
            },
            "mood": {
                "type": "score",
                "instructions": "How cross is the writer?",
                "criteria": ["calm", "annoyed", "angry"],
            },
        },
    }
    assert answers["team"].choice == "refunds"
    assert answers["team"].probabilities == {"orders": 0.04, "refunds": 0.96}
    assert answers["team"].confidence == 0.92
    # The score falls between two levels, and `level` is the nearest one.
    assert (answers["mood"].score, answers["mood"].level) == (1.6, "angry")


def test_strands_reads_a_real_answer_from_the_server():
    """The exact reply of strands-decider 0.6.0, E2B v2, to the two questions in the setup guide."""
    real = {
        "model": "e2b-v2",
        "answers": {
            "team": {
                "type": "choice",
                "choice": "refunds",
                "probabilities": {"orders": 0.0007, "refunds": 0.9993},
                "confidence": 0.9987,
            },
            "frustration": {
                "type": "score",
                "score": 2.0008,
                "legend": {"0": "calm", "1": "mildly annoyed", "2": "frustrated", "3": "angry"},
                "probabilities": {"0": 0.004, "1": 0.0963, "2": 0.7946, "3": 0.1051},
                "confidence": 0.6892,
            },
        },
        "usage": {"input_tokens": 182, "output_tokens": 2},
        "latency_ms": 1435.9,
    }
    asked = [
        ChoiceQuestion(
            "team",
            "Which team should handle this customer message?",
            {"orders": "Where an order is", "refunds": "Money back and returns"},
        ),
        ScoreQuestion(
            "frustration",
            "How frustrated does the customer sound?",
            ("calm", "mildly annoyed", "frustrated", "angry"),
        ),
    ]
    answers = strands(Server(body=real)).ask_typed({"user_message": "PRIVATE-TEXT"}, asked)
    assert (answers["team"].choice, answers["team"].confidence) == ("refunds", 0.9987)
    assert answers["frustration"].level == "frustrated"
    # The per-level probabilities arrive keyed by position, and come back named.
    assert answers["frustration"].probabilities == {
        "calm": 0.004,
        "mildly annoyed": 0.0963,
        "frustrated": 0.7946,
        "angry": 0.1051,
    }


def test_strands_manages_without_the_per_level_probabilities():
    body = {"model": "sample", "answers": {"mood": {"score": 1.0, "confidence": 0.5}}}
    answer = strands(Server(body=body)).ask_typed(STATE, TYPED_QUESTIONS[1:])["mood"]
    assert (answer.level, answer.probabilities) == ("annoyed", None)


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param(
            {"team": {"choice": "billing", "probabilities": {}, "confidence": 0.9}},
            id="an option that was never offered",
        ),
        pytest.param(
            {"team": {"choice": "orders", "probabilities": {"orders": 0.5}, "confidence": 0.9}},
            id="a missing probability",
        ),
        pytest.param(
            {
                "team": {
                    "choice": "orders",
                    "probabilities": {"orders": 2, "refunds": 0},
                    "confidence": 0.9,
                }
            },
            id="a probability above one",
        ),
        pytest.param({"mood": {"score": 9.0, "confidence": 0.5}}, id="a score off the scale"),
        pytest.param({"mood": {"score": "high", "confidence": 0.5}}, id="a score that is text"),
        pytest.param({"mood": {"score": 1.0, "confidence": None}}, id="no confidence"),
    ],
)
def test_strands_refuses_an_unusable_typed_answer(answers):
    asked = [one for one in TYPED_QUESTIONS if one.id in answers]
    server = Server(body={"model": "sample", "answers": answers})
    with pytest.raises(ModelError) as caught:
        strands(server).ask_typed(STATE, asked)
    assert "PRIVATE-TEXT" not in str(caught.value)


def test_gemini_request():
    server = Server(body=GOOD)
    gemini(server).ask(STATE, QUESTIONS[:1])
    request = server.requests[0]
    assert request.url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert request.headers["x-goog-api-key"] == "placeholder"
    body = json.loads(request.content)
    assert body["model"] == "gemini-decision-2"
    assert json.loads(body["input"]) == STATE
    assert body["questions"] == {
        "first": {
            "type": "noul",
            "instructions": "Is it first?",
            "criteria": {
                "true_description": "It is first.",
                "false_description": "It is not first.",
            },
        }
    }


@BOTH
@pytest.mark.parametrize("status", [400, 401, 422, 429, 500, 503])
def test_http_errors_fail_after_one_try(connect, status):
    server = Server(status=status, body={"error": {"message": "PRIVATE-TEXT"}})
    with pytest.raises(ModelError, match=str(status)) as caught:
        connect(server).ask(STATE, QUESTIONS)
    assert len(server.requests) == 1
    assert "PRIVATE-TEXT" not in str(caught.value)


@BOTH
def test_timeout(connect):
    server = Server(error=httpx.ReadTimeout)
    with pytest.raises(ModelTimeoutError) as caught:
        connect(server).ask(STATE, QUESTIONS)
    assert len(server.requests) == 1
    assert "PRIVATE-TEXT" not in str(caught.value)


def test_strands_server_not_running():
    with pytest.raises(ModelUnavailableError):
        strands(Server(error=httpx.ConnectError)).ask(STATE, QUESTIONS)


def test_gemini_cannot_be_reached():
    with pytest.raises(ModelError):
        gemini(Server(error=httpx.ConnectError)).ask(STATE, QUESTIONS)


@BOTH
@pytest.mark.parametrize(
    "server",
    [
        Server(text="not json"),
        Server(body={}),
        Server(body={"answers": {}}),
        Server(body={"answers": {"first": {"type": "noul", "noul": 0.9}}}),
    ],
    ids=["not json", "no answers", "empty answers", "one answer missing"],
)
def test_unexpected_responses(connect, server):
    with pytest.raises(ModelError):
        connect(server).ask(STATE, QUESTIONS)


def test_gemini_content_filter():
    body = {"answers": {}, "prompt_feedback": {"block_reason": "PROHIBITED_CONTENT"}}
    with pytest.raises(ModelFilteredError):
        gemini(Server(body=body)).ask(STATE, QUESTIONS)


@BOTH
def test_guard_with_a_connected_model(connect):
    body = {"answers": {"injection": {"type": "noul", "noul": 0.95}}}
    result = InputGuard(connect(Server(body=body)), Settings()).check("Some text")
    assert (result.verdict, result.reason) == (Verdict.BLOCK, Reason.SCORED)


@BOTH
def test_guard_blocks_the_reply_when_the_model_fails(connect):
    guard = ReplyGuard(connect(Server(status=500, body={})), Settings())
    result = guard.check("Some reply", ["A fact"])
    assert (result.verdict, result.reason) == (Verdict.BLOCK, Reason.ERROR)


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8000", "http://localhost:8000/", "https://decider.example.com"]
)
def test_safe_urls_are_accepted(url):
    assert strands(Server(body=GOOD), url).ask(STATE, QUESTIONS)["first"] == 0.9


@pytest.mark.parametrize(
    "url",
    [
        "http://decider.example.com",
        "http://127.0.0.1.example.com",
        "http://localhost@example.com",
        "https://name@decider.example.com",
        "https://",
        "ftp://127.0.0.1",
        "127.0.0.1:8000",
    ],
)
def test_unsafe_urls_are_rejected(url):
    with pytest.raises(ValueError):
        strands(Server(), url)


@BOTH
def test_recorder_keeps_the_real_request_and_response(connect):
    server, recorder = Server(body=GOOD), Recorder()
    connect(server, recorder=recorder).ask(STATE, QUESTIONS)
    (exchange,) = recorder.take()
    assert exchange.request == json.loads(server.requests[0].content)
    assert (exchange.status, exchange.response) == (200, GOOD)
    assert "placeholder" not in repr(exchange)  # The API key
    assert recorder.take() == []


@BOTH
def test_recorder_when_things_go_wrong(connect):
    recorder = Recorder()
    with pytest.raises(ModelError):
        connect(Server(status=500, text="not json"), recorder=recorder).ask(STATE, QUESTIONS)
    with pytest.raises(ModelTimeoutError):
        connect(Server(error=httpx.ReadTimeout), recorder=recorder).ask(STATE, QUESTIONS)
    failed, timed_out = recorder.take()
    assert (failed.status, failed.response) == (500, "not json")
    assert (timed_out.status, timed_out.response) == (None, None)
