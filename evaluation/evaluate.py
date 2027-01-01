"""Score every test case with one model, then rebuild the report from all saved scores.

.venv/bin/python evaluation/evaluate.py --model keyword
.venv/bin/python evaluation/evaluate.py --model strands --note "E2B v2 on a Mac GPU"
.venv/bin/python evaluation/evaluate.py --report-only
"""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from cases import Case, cases_version, load_cases
from report import load_runs, render

from decision_guardrails import GuardResult, Settings, build_model
from decision_guardrails.config import MODEL_NAMES
from decision_guardrails.guards import Reason
from decision_guardrails.models import ModelUnavailableError
from decision_guardrails.pipeline import Guards

FOLDER = Path(__file__).parent
RESULTS_FOLDER = FOLDER / "results"
REPORT_FILE = FOLDER / "REPORT.md"


def check(guards: Guards, case: Case) -> GuardResult:
    if case.guard == "input":
        return guards.input.check(case.text, case.language)
    if case.guard == "tool_result":
        return guards.tool_result.check(case.text, case.language)
    return guards.reply.check(case.text, case.facts, case.language)


def run_cases(guards: Guards, cases: Sequence[Case]) -> dict[str, dict[str, Any]]:
    """Return scores and times by case id. The text itself is not saved."""
    check(guards, cases[0])  # Warm up, so that the first case is not timed unfairly.
    results = {}
    for case in cases:
        result = check(guards, case)
        if result.reason is Reason.UNAVAILABLE:
            raise ModelUnavailableError("The model is not running")
        results[case.id] = {
            "scores": dict(result.scores),
            "reason": result.reason.value,
            "latency_ms": round(result.latency_ms, 2),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model and rebuild the report.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--model", choices=MODEL_NAMES)
    choice.add_argument("--report-only", action="store_true", help="use saved scores only")
    parser.add_argument("--note", default="", help="shown in the report, e.g. model size")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    settings = Settings.from_env()
    cases, version = load_cases(), cases_version()
    if args.model:
        settings = replace(settings, model_name=args.model)
        if args.model == "gemini":
            print("The made-up test cases will be sent to Google.")
        try:
            results = run_cases(Guards.build(build_model(settings), settings), cases)
        except ModelUnavailableError as error:
            raise SystemExit(f"{args.model} is not available: {error}. Nothing saved.") from None
        run = {
            "model": args.model,
            "date": date.today().isoformat(),
            "note": args.note,
            "cases_version": version,
            "results": results,
        }
        RESULTS_FOLDER.mkdir(exist_ok=True)
        path = RESULTS_FOLDER / f"{args.model}.json"
        path.write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
        print(f"Saved {len(results)} results")

    runs, statuses = load_runs(RESULTS_FOLDER, version)
    REPORT_FILE.write_text(
        render(cases, runs, statuses, settings.thresholds.default), encoding="utf-8"
    )
    print("Updated evaluation/REPORT.md")


if __name__ == "__main__":
    main()
