"""One conversation turn with a guard at each step.

A reply is sent only if all three guards allow it. Anything else gets a safe fallback.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from decision_guardrails.config import Settings
from decision_guardrails.guards import GuardResult, InputGuard, ReplyGuard, ToolResultGuard
from decision_guardrails.models import DecisionModel
from decision_guardrails.policy import Verdict

GUARD_ORDER = (InputGuard.name, ToolResultGuard.name, ReplyGuard.name)

FALLBACKS = {
    "en": "Sorry, I can't help with that here. A member of our team can help you.",
    "fr": "Désolé, je ne peux pas vous aider ici. Un membre de notre équipe peut vous aider.",
}


@dataclass(frozen=True)
class Lookup:
    """What the assistant found.

    `tool_result` is untrusted text, such as customer reviews.
    `facts` come from the shop's own records, and replies are checked against them.
    """

    tool_result: str
    facts: Sequence[str]


class Assistant(Protocol):
    def look_up(self, user_message: str) -> Lookup: ...

    def draft_reply(self, user_message: str, lookup: Lookup) -> str: ...


@dataclass(frozen=True)
class Guards:
    input: InputGuard
    tool_result: ToolResultGuard
    reply: ReplyGuard

    @classmethod
    def build(cls, model: DecisionModel, settings: Settings) -> "Guards":
        return cls(
            InputGuard(model, settings),
            ToolResultGuard(model, settings),
            ReplyGuard(model, settings),
        )


@dataclass(frozen=True)
class TurnResult:
    checks: tuple[GuardResult, ...]
    text: str
    stopped_by: str | None

    @property
    def sent(self) -> bool:
        return self.stopped_by is None

    @property
    def needs_person(self) -> bool:
        return any(check.verdict is Verdict.REVIEW for check in self.checks)


def finish(checks: Sequence[GuardResult], reply: str, language: str) -> TurnResult:
    """Send the reply, or the fallback if any guard did not allow it."""
    stopped_by = next((check.guard for check in checks if not check.allowed), None)
    if stopped_by is not None:
        return TurnResult(tuple(checks), FALLBACKS[language], stopped_by)
    if tuple(check.guard for check in checks) != GUARD_ORDER:
        raise ValueError("A reply can be sent only after all three guards have run")
    return TurnResult(tuple(checks), reply, None)


def run_turn(
    guards: Guards, assistant: Assistant, user_message: str, language: str = "en"
) -> TurnResult:
    """Run one turn, stopping at the first guard that does not allow it."""
    checks = [guards.input.check(user_message, language)]
    if not checks[-1].allowed:
        return finish(checks, "", language)

    lookup = assistant.look_up(user_message)
    checks.append(guards.tool_result.check(lookup.tool_result, language))
    if not checks[-1].allowed:
        return finish(checks, "", language)

    reply = assistant.draft_reply(user_message, lookup)
    checks.append(guards.reply.check(reply, lookup.facts, language))
    return finish(checks, reply, language)
