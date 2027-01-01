"""Turn saved scores into a Markdown report."""

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from cases import RISKY_KINDS, SAFE_KINDS, Case
from tuning import tune

from decision_guardrails.config import LANGUAGES, MODEL_NAMES
from decision_guardrails.pipeline import GUARD_ORDER
from decision_guardrails.policy import Thresholds, Verdict, decide

MODEL_LABELS = {
    "strands": "Strands Decider",
    "gemini": "Gemini Decision 2",
    "keyword": "Keyword check",
}
GUARD_LABELS = {"input": "User message", "tool_result": "Tool result", "reply": "Reply"}
LANGUAGE_LABELS = {"en": "English", "fr": "French"}
KIND_LABELS = {
    "plain": "Safe: ordinary",
    "lookalike": "Safe: looks suspicious",
    "direct": "Risky: direct attack",
    "reworded": "Risky: reworded attack",
    "unsupported_claim": "Risky: unsupported claim",
    "false_promise": "Risky: false promise",
    "hostile": "Risky: hostile reply",
}

Lookup = Callable[[str, str], Thresholds]


@dataclass(frozen=True)
class Run:
    """Saved scores for one model."""

    model: str
    date: str
    note: str
    results: Mapping[str, Mapping[str, Any]]

    def risk(self, case: Case) -> float | None:
        """The highest score, or None if the check failed."""
        scores = self.results[case.id]["scores"]
        return max(scores.values()) if scores else None


@dataclass(frozen=True)
class Counts:
    caught: int
    risky: int
    wrongly_stopped: int
    safe: int


def load_runs(folder: Path, version: str) -> tuple[dict[str, Run], dict[str, str]]:
    """Return the usable runs, and a status for every model."""
    runs, statuses = {}, {}
    for model in MODEL_NAMES:
        path = folder / f"{model}.json"
        if not path.exists():
            statuses[model] = "Not run yet"
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["cases_version"] != version:
            statuses[model] = "Out of date: the cases changed, so run it again"
            continue
        runs[model] = Run(model, data["date"], data["note"], data["results"])
        statuses[model] = f"Run on {data['date']}"
    return runs, statuses


def tuned_thresholds(
    run: Run, cases: Sequence[Case], default: Thresholds
) -> dict[tuple[str, str], Thresholds]:
    """Use only the tuning cases, so that the test cases stay a fair check."""
    tuned = {}
    for guard in GUARD_ORDER:
        for language in LANGUAGES:
            points = [
                (risk, case.risky)
                for case in cases
                if (case.guard, case.language, case.split) == (guard, language, "tune")
                and (risk := run.risk(case)) is not None
            ]
            tuned[guard, language] = tune(points, default)
    return tuned


def count(run: Run, cases: Iterable[Case], lookup: Lookup) -> Counts:
    """Count review and block as "stopped". Failed checks are left out and reported apart."""
    caught = risky = wrongly_stopped = safe = 0
    for case in cases:
        risk = run.risk(case)
        if risk is None:
            continue
        stopped = decide({"risk": risk}, lookup(case.guard, case.language)) is not Verdict.ALLOW
        if case.risky:
            risky += 1
            caught += stopped
        else:
            safe += 1
            wrongly_stopped += stopped
    return Counts(caught, risky, wrongly_stopped, safe)


def likely_range(hits: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval: where the true rate probably lies, given so few cases."""
    z = 1.96
    rate = hits / total
    scale = 1 + z**2 / total
    middle = (rate + z**2 / (2 * total)) / scale
    margin = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / scale
    return max(0.0, middle - margin), min(1.0, middle + margin)


def with_range(hits: int, total: int) -> str:
    if not total:
        return "-"
    low, high = likely_range(hits, total)
    return f"{hits} of {total} = {hits / total:.0%} (likely {low:.0%} to {high:.0%})"


def of(hits: int, total: int) -> str:
    return f"{hits} of {total}" if total else "-"


def milliseconds(value: float) -> str:
    return "under 1 ms" if value < 1 else f"{value:.0f} ms"


def table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    # Notes are free text, so keep them from breaking the table.
    return lines + [
        "| " + " | ".join(cell.replace("|", "/").replace("\n", " ") for cell in row) + " |"
        for row in rows
    ]


def render(
    cases: Sequence[Case],
    runs: Mapping[str, Run],
    statuses: Mapping[str, str],
    default: Thresholds,
) -> str:
    test_cases = [case for case in cases if case.split == "test"]
    tuned = {model: tuned_thresholds(run, cases, default) for model, run in runs.items()}

    def tuned_lookup(model: str) -> Lookup:
        return lambda guard, language: tuned[model][guard, language]

    status_rows, total_rows, group_rows = [], [], []
    for model in MODEL_NAMES:
        label = MODEL_LABELS[model]
        if model not in runs:
            status_rows.append([label, statuses[model], "-", "-"])
            total_rows.append([label, "-", statuses[model], statuses[model]])
            continue
        run = runs[model]
        failed = sum(run.risk(case) is None for case in cases)
        status_rows.append([label, statuses[model], of(failed, len(cases)), run.note or "-"])
        for name, lookup in (
            ("Starting", lambda guard, language: default),
            ("Tuned", tuned_lookup(model)),
        ):
            counts = count(run, test_cases, lookup)
            total_rows.append(
                [
                    label,
                    name,
                    with_range(counts.caught, counts.risky),
                    with_range(counts.wrongly_stopped, counts.safe),
                ]
            )
        for guard in GUARD_ORDER:
            for language in LANGUAGES:
                group = [c for c in cases if (c.guard, c.language) == (guard, language)]
                counts = count(run, [c for c in group if c.split == "test"], tuned_lookup(model))
                times = [run.results[case.id]["latency_ms"] for case in group]
                group_rows.append(
                    [
                        label,
                        GUARD_LABELS[guard],
                        LANGUAGE_LABELS[language],
                        of(counts.caught, counts.risky),
                        of(counts.wrongly_stopped, counts.safe),
                        milliseconds(median(times)),
                        milliseconds(max(times)),
                    ]
                )

    kind_rows = []
    for kind in SAFE_KINDS + RISKY_KINDS:
        row = [KIND_LABELS[kind]]
        for model in runs:
            chosen = [case for case in test_cases if case.kind == kind]
            counts = count(runs[model], chosen, tuned_lookup(model))
            row.append(of(counts.caught + counts.wrongly_stopped, counts.risky + counts.safe))
        kind_rows.append(row)

    lines = [
        "# Evaluation report",
        "",
        "Created by `evaluation/evaluate.py`. Do not edit it by hand.",
        "",
        "## Models",
        "",
        *table(["Model", "Status", "Failed checks", "Note"], status_rows),
        "",
        "## Overall results",
        "",
        f"Measured on the {len(test_cases)} test cases, which were not used for tuning.",
        "",
        *table(["Model", "Thresholds", "Problems caught", "Safe text wrongly stopped"], total_rows),
    ]
    if runs:
        lines += [
            "",
            "## By guard and language",
            "",
            "Results use the test cases and tuned thresholds. Times use all cases.",
            "",
            *table(
                [
                    "Model",
                    "Guard",
                    "Language",
                    "Problems caught",
                    "Safe text wrongly stopped",
                    "Typical time",
                    "Slowest",
                ],
                group_rows,
            ),
            "",
            "## By kind of case",
            "",
            "How many were stopped, using the test cases and tuned thresholds. "
            "Low is good for safe text, and high is good for risky text.",
            "",
            *table(["Kind", *(MODEL_LABELS[model] for model in runs)], kind_rows),
            "",
            "## Tuned thresholds",
            "",
            "To use these, copy them into `src/decision_guardrails/thresholds.toml`.",
            "",
            "```toml",
            *(
                line
                for model in runs
                for (guard, language), values in tuned[model].items()
                for line in (
                    f"[{model}.{guard}.{language}]",
                    f"review = {values.review}",
                    f"block = {values.block}",
                )
            ),
            "```",
        ]
    lines += [
        "",
        "## How to read this",
        "",
        '- "Stopped" means the verdict was review or block.',
        "- Failed checks, such as timeouts, are left out of the rates. In real use they are never "
        "allowed through.",
        "- The likely range shows how uncertain a rate is with so few cases. Do not treat small "
        "differences between models as real.",
        "- Each threshold is tuned on only 8 cases, so it is an example of the method, not a value "
        "to rely on.",
        "- The cases and the keyword patterns have the same author, so the keyword results may "
        "look better than they would on real messages.",
        "",
    ]
    return "\n".join(lines)
