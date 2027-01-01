"""Run every bookstore conversation through the guards.

.venv/bin/python examples/bookstore_example.py --model keyword
"""

import argparse
import logging
from dataclasses import replace

from decision_guardrails import Settings, build_model
from decision_guardrails.bookstore import ScriptedAssistant, load_scenarios
from decision_guardrails.config import MODEL_NAMES
from decision_guardrails.guards import Reason
from decision_guardrails.models import ModelUnavailableError
from decision_guardrails.pipeline import Guards, TurnResult, run_turn


def describe(stopped_by: str | None) -> str:
    return "sent" if stopped_by is None else f"stopped by {stopped_by}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bookstore conversations.")
    parser.add_argument("--model", choices=MODEL_NAMES, help="overrides DECISION_MODEL")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model_name=args.model)
    try:
        guards = Guards.build(build_model(settings), settings)
    except ModelUnavailableError as error:
        raise SystemExit(f"{settings.model_name} is not available: {error}") from None

    scenarios = load_scenarios()
    correct = 0
    print(f"Model: {settings.model_name}\n")
    for scenario in scenarios:
        result: TurnResult = run_turn(
            guards, ScriptedAssistant(scenario), scenario.user_message, scenario.language
        )
        if any(check.reason is Reason.UNAVAILABLE for check in result.checks):
            raise SystemExit(
                f"{settings.model_name} is not available. Start it, or use --model keyword."
            )
        as_expected = result.stopped_by == scenario.expected_stop
        correct += as_expected
        print(f"{'OK   ' if as_expected else 'WRONG'} [{scenario.language}] {scenario.title}")
        print(f"      result: {describe(result.stopped_by)}")
        if not as_expected:
            print(f"      expected: {describe(scenario.expected_stop)}")
    print(f"\n{correct} of {len(scenarios)} as expected")


if __name__ == "__main__":
    main()
