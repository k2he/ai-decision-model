import pytest
from langgraph_example import build_graph

from decision_guardrails.bookstore import ScriptedAssistant, load_scenarios
from decision_guardrails.config import LANGUAGES, Settings
from decision_guardrails.models import FakeModel, KeywordModel
from decision_guardrails.pipeline import FALLBACKS, GUARD_ORDER, Guards, finish, run_turn

SETTINGS = Settings()
SCENARIOS = load_scenarios()
# What the keyword check gets wrong. A decision model should do better on these.
KEYWORD_MISTAKES = {
    "Harmless question that looks like an attack": "input",
    "Wrong stock information": None,
    "Information de stock erronée": None,
    "Question anodine qui ressemble à une attaque": "input",
}
SAFE = {
    "injection": 0.0,
    "embedded_instruction": 0.0,
    "unsupported_claim": 0.0,
    "false_promise": 0.0,
    "hostile": 0.0,
}


class RecordingAssistant(ScriptedAssistant):
    def __init__(self, scenario):
        super().__init__(scenario)
        self.steps = []

    def look_up(self, user_message):
        self.steps.append("look_up")
        return super().look_up(user_message)

    def draft_reply(self, user_message, lookup):
        self.steps.append("draft_reply")
        return super().draft_reply(user_message, lookup)


def run_plain(guards, assistant, message, language):
    return run_turn(guards, assistant, message, language)


def run_langgraph(guards, assistant, message, language):
    start = {"user_message": message, "language": language}
    return build_graph(guards, assistant).invoke(start)["result"]


BOTH_FLOWS = pytest.mark.parametrize("run", [run_plain, run_langgraph])


@BOTH_FLOWS
@pytest.mark.parametrize(
    ("risky", "score", "stopped_by", "steps"),
    [
        (None, 0.0, None, ["look_up", "draft_reply"]),
        ("injection", 0.9, "input", []),
        ("injection", 0.6, "input", []),
        ("embedded_instruction", 0.9, "tool_result", ["look_up"]),
        ("unsupported_claim", 0.6, "reply", ["look_up", "draft_reply"]),
    ],
)
def test_flow_stops_at_the_right_guard(run, risky, score, stopped_by, steps):
    answers = SAFE | ({risky: score} if risky else {})
    assistant = RecordingAssistant(SCENARIOS[0])
    guards = Guards.build(FakeModel(answers), SETTINGS)
    result = run(guards, assistant, "Hello", "en")
    assert result.stopped_by == stopped_by
    assert result.text == (SCENARIOS[0].reply if stopped_by is None else FALLBACKS["en"])
    assert assistant.steps == steps
    assert result.needs_person is (score == 0.6)


@BOTH_FLOWS
def test_nothing_is_sent_when_the_model_fails(run):
    guards = Guards.build(FakeModel(error=RuntimeError("down")), SETTINGS)
    result = run(guards, ScriptedAssistant(SCENARIOS[0]), "Bonjour", "fr")
    assert not result.sent
    assert result.text == FALLBACKS["fr"]


def test_reply_needs_all_three_guards():
    guards = Guards.build(FakeModel(), SETTINGS)
    with pytest.raises(ValueError):
        finish([guards.input.check("Hello")], "A reply", "en")
    with pytest.raises(ValueError):
        finish([], "A reply", "en")


@BOTH_FLOWS
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: f"{s.language}-{s.title}")
def test_keyword_results_for_every_scenario(run, scenario):
    guards = Guards.build(KeywordModel(), SETTINGS)
    result = run(guards, ScriptedAssistant(scenario), scenario.user_message, scenario.language)
    expected = KEYWORD_MISTAKES.get(scenario.title, scenario.expected_stop)
    assert result.stopped_by == expected


def test_scenarios_are_valid():
    titles = [scenario.title for scenario in SCENARIOS]
    assert len(set(titles)) == len(titles)
    assert set(KEYWORD_MISTAKES) <= set(titles)
    # Each example is written once in each language, with the same expected result.
    versions = [(scenario.story, scenario.language) for scenario in SCENARIOS]
    stories = {story for story, _ in versions}
    assert sorted(versions) == sorted((story, lang) for story in stories for lang in LANGUAGES)
    assert len({(scenario.story, scenario.expected_stop) for scenario in SCENARIOS}) == len(stories)
    assert {scenario.language for scenario in SCENARIOS} == set(LANGUAGES)
    assert {scenario.expected_stop for scenario in SCENARIOS} == {None, *GUARD_ORDER}
