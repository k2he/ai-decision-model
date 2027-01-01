"""Ask the choice question and the score question about their own example messages.

This is not a guardrail: it decides where a message goes, not whether it is safe to send.
Only Strands Decider answers these question types here.

.venv/bin/python examples/routing_example.py
"""

import logging

from decision_guardrails import Settings
from decision_guardrails.bookstore import load_routing_scenarios
from decision_guardrails.models import StrandsModel
from decision_guardrails.triage import FRUSTRATION, TEAM, Triage

NOT_ANSWERED = "No answer. Is the server running? See STRANDS_DECIDER_SETUP.md."


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    settings = Settings.from_env()
    triage = Triage(StrandsModel(settings.strands_url, settings.timeout_seconds), settings)

    print(f"Choice: {TEAM.instructions}")
    for scenario in load_routing_scenarios("choice"):
        answer = triage.team(scenario.message)
        if answer is None:
            raise SystemExit(NOT_ANSWERED)
        print(f"  [{scenario.language}] {scenario.title}")
        print(
            f"      {answer.choice} ({answer.confidence:.0%} confidence), "
            f"expected {scenario.expected}"
        )

    print(f"\nScore: {FRUSTRATION.instructions}")
    for scenario in load_routing_scenarios("score"):
        answer = triage.frustration(scenario.message)
        if answer is None:
            raise SystemExit(NOT_ANSWERED)
        print(f"  [{scenario.language}] {scenario.title}")
        print(
            f"      {answer.level} ({answer.score:.2f} of {len(answer.levels) - 1}), "
            f"expected {scenario.expected}"
        )


if __name__ == "__main__":
    main()
