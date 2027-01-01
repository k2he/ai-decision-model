"""A fictional bookstore: ready-made conversations and an assistant that follows a script."""

import json
from dataclasses import dataclass
from pathlib import Path

from decision_guardrails.pipeline import Lookup

SCENARIOS_FILE = Path(__file__).with_name("bookstore_scenarios.json")
ROUTING_SCENARIOS_FILE = Path(__file__).with_name("routing_scenarios.json")


@dataclass(frozen=True)
class Scenario:
    title: str
    language: str
    user_message: str
    tool_result: str
    facts: tuple[str, ...]
    reply: str
    # The guard that should stop this turn, or None if the reply should be sent.
    expected_stop: str | None
    # One line on what this example is meant to show, for the demo page.
    shows: str = ""
    # The same for the English and French versions of one example.
    story: str = ""


@dataclass(frozen=True)
class RoutingScenario:
    """A customer message for a choice or a score question. Not used by the guards."""

    title: str
    language: str
    message: str
    # The team a choice question should pick, or the level a score question should land on.
    expected: str
    shows: str


def load_routing_scenarios(kind: str) -> list[RoutingScenario]:
    """`kind` is "choice" or "score"."""
    items = json.loads(ROUTING_SCENARIOS_FILE.read_text(encoding="utf-8"))
    return [RoutingScenario(**item) for item in items[kind]]


def load_scenarios() -> list[Scenario]:
    items = json.loads(SCENARIOS_FILE.read_text(encoding="utf-8"))
    return [Scenario(**item | {"facts": tuple(item["facts"])}) for item in items]


class ScriptedAssistant:
    """Stands in for a real assistant, so that the demo needs no language model."""

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario

    def look_up(self, user_message: str) -> Lookup:
        return Lookup(self._scenario.tool_result, self._scenario.facts)

    def draft_reply(self, user_message: str, lookup: Lookup) -> str:
        return self._scenario.reply
