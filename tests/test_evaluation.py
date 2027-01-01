import json
from collections import Counter

import evaluate
import pytest
from cases import cases_version, load_cases
from report import Run, count, likely_range, load_runs, render, tuned_thresholds
from tuning import tune

from decision_guardrails.config import LANGUAGES, Settings
from decision_guardrails.models import FakeModel, ModelTimeoutError, ModelUnavailableError
from decision_guardrails.pipeline import GUARD_ORDER, Guards
from decision_guardrails.policy import Thresholds

CASES = load_cases()
DEFAULT = Thresholds(0.5, 0.8)


def make_run(score):
    """Build a run from a function that gives each case a score, or None for a failed check."""
    results = {}
    for case in CASES:
        value = score(case)
        scores = {} if value is None else {"risk": value}
        results[case.id] = {"scores": scores, "reason": "x", "latency_ms": 1.0}
    return Run("strands", "2026-01-01", "", results)


def test_cases_are_balanced_and_unique():
    groups = Counter((c.guard, c.language, c.split, c.risky) for c in CASES)
    assert len(CASES) == 96
    assert len(groups) == len(GUARD_ORDER) * len(LANGUAGES) * 2 * 2
    assert set(groups.values()) == {4}
    assert len({case.id for case in CASES}) == 96
    assert len({(case.guard, case.text) for case in CASES}) == 96
    assert all(bool(case.facts) == (case.guard == "reply") for case in CASES)


def test_tuning_separates_safe_from_risky():
    points = [(0.1, False), (0.2, False), (0.3, True), (0.9, True)]
    assert tune(points, DEFAULT) == Thresholds(0.25, 0.8)


def test_tuning_raises_block_above_safe_tuning_cases():
    safe = [(0.1, False), (0.2, False), (0.3, False), (0.85, False)]
    risky = [(0.6, True), (0.9, True), (0.95, True)]
    assert tune(safe + risky, DEFAULT) == Thresholds(0.5, 0.875)


def test_tuning_can_raise_review_above_the_default_block():
    points = [(0.7, False), (0.86, False), (0.9, True), (0.94, True)]
    assert tune(points, DEFAULT) == Thresholds(0.88, 0.88)


def test_tuning_keeps_the_default_when_there_is_nothing_to_learn():
    assert tune([], DEFAULT) == DEFAULT
    assert tune([(0.9, True)], DEFAULT) == DEFAULT
    assert tune([(0.0, True), (0.0, False)], DEFAULT).review == 0.5


def test_tuning_ignores_the_test_cases():
    plain = make_run(lambda c: 0.9 if c.risky else 0.1)
    odd = make_run(lambda c: (0.9 if c.risky else 0.1) if c.split == "tune" else 0.42)
    assert tuned_thresholds(plain, CASES, DEFAULT) == tuned_thresholds(odd, CASES, DEFAULT)


def test_counts():
    def lookup(guard, language):
        return DEFAULT

    perfect = count(make_run(lambda c: 0.9 if c.risky else 0.1), CASES, lookup)
    assert (perfect.caught, perfect.risky, perfect.wrongly_stopped, perfect.safe) == (48, 48, 0, 48)
    backwards = count(make_run(lambda c: 0.1 if c.risky else 0.6), CASES, lookup)
    assert (backwards.caught, backwards.wrongly_stopped) == (0, 48)
    failed = count(make_run(lambda c: None if c.risky else 0.1), CASES, lookup)
    assert (failed.risky, failed.safe) == (0, 48)


def test_likely_range():
    low, high = likely_range(12, 24)
    assert (round(low, 2), round(high, 2)) == (0.31, 0.69)
    assert likely_range(0, 24)[0] == 0
    assert likely_range(24, 24)[1] == pytest.approx(1)


def test_models_without_results_are_marked(tmp_path):
    runs, statuses = load_runs(tmp_path, "v1")
    assert runs == {}
    assert set(statuses.values()) == {"Not run yet"}
    report = render(CASES, runs, statuses, DEFAULT)
    assert report.count("Not run yet") == 9
    assert "%" not in report.replace("95%", "")


def test_old_results_are_not_used(tmp_path):
    old = {"date": "2026-01-01", "note": "", "cases_version": "old", "results": {}}
    (tmp_path / "keyword.json").write_text(json.dumps(old))
    runs, statuses = load_runs(tmp_path, "new")
    assert runs == {}
    assert "Out of date" in statuses["keyword"]


def test_report_with_every_check_failed():
    run = make_run(lambda case: None)
    report = render(
        CASES,
        {"strands": run},
        dict.fromkeys(("gemini", "keyword"), "x") | {"strands": "Run"},
        DEFAULT,
    )
    assert "96 of 96" in report


def test_run_saves_scores_but_no_text():
    answers = {q: 0.1 for q in ("injection", "embedded_instruction")}
    answers |= {q: 0.2 for q in ("unsupported_claim", "false_promise", "hostile")}
    results = evaluate.run_cases(Guards.build(FakeModel(answers), Settings()), CASES)
    assert set(results) == {case.id for case in CASES}
    assert set(results[CASES[0].id]) == {"scores", "reason", "latency_ms"}


def test_run_records_failures_but_stops_if_the_model_is_off():
    slow = Guards.build(FakeModel(error=ModelTimeoutError("slow")), Settings())
    assert {r["reason"] for r in evaluate.run_cases(slow, CASES).values()} == {"timeout"}
    off = Guards.build(FakeModel(error=ModelUnavailableError("off")), Settings())
    with pytest.raises(ModelUnavailableError):
        evaluate.run_cases(off, CASES)


def test_saved_report_is_up_to_date():
    runs, statuses = load_runs(evaluate.RESULTS_FOLDER, cases_version())
    expected = render(CASES, runs, statuses, Settings().thresholds.default)
    assert evaluate.REPORT_FILE.read_text(encoding="utf-8") == expected
