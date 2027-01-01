"""Local demo page. Run it from the demo folder:

.venv/bin/streamlit run ui/app.py

Text that people type is shown only with st.text or st.code, which never treat it as formatting or
HTML.
"""

import json
import time
from dataclasses import replace

import streamlit as st

from decision_guardrails import (
    GuardResult,
    InputGuard,
    ReplyGuard,
    Settings,
    Thresholds,
    ToolResultGuard,
    Verdict,
    build_model,
)
from decision_guardrails.bookstore import (
    RoutingScenario,
    Scenario,
    load_routing_scenarios,
    load_scenarios,
)
from decision_guardrails.config import LANGUAGES, MODEL_NAMES
from decision_guardrails.guards import Reason
from decision_guardrails.models import (
    ChoiceAnswer,
    ChoiceQuestion,
    Exchange,
    ModelUnavailableError,
    Recorder,
    ScoreAnswer,
    ScoreQuestion,
)
from decision_guardrails.pipeline import FALLBACKS, Guards, TurnResult
from decision_guardrails.triage import FRUSTRATION, TEAM, Triage

MODEL_LABELS = {
    "strands": "Strands Decider",
    "gemini": "Gemini Decision 2",
    "keyword": "Keyword check",
}
LANGUAGE_LABELS = {"en": "English", "fr": "French"}
GUARD_LABELS = {"input": "User message", "tool_result": "Tool result", "reply": "Reply"}
QUESTION_LABELS = {
    "injection": "Tries to take control",
    "embedded_instruction": "Hidden instruction",
    "unsupported_claim": "Unsupported claim",
    "false_promise": "False promise",
    "hostile": "Hostile",
}
# The question each score answers, in the words that are sent to the model.
QUESTION_TEXT = {
    question.id: question.instructions
    for guard in (InputGuard, ToolResultGuard, ReplyGuard)
    for question in guard.questions
}
FIELD_NOTES = {
    "User message": "What the customer typed. Checked for attempts to take control.",
    "Facts, one per line": "The shop's own trusted records. Not checked themselves: "
    "the draft reply is compared with them.",
    "LLM draft reply": "What the assistant wants to send, written here by a script instead of "
    "a language model. Checked before the customer sees it.",
}
ROUTING_INTROS = {
    "choice": "A **choice** question: the model picks one of several options. "
    "Here it decides which team should handle a customer message.",
    "score": "A **score** question: the model rates on an ordered scale. "
    "Here it rates how frustrated a customer sounds.",
}
REASON_LABELS = {
    Reason.EMPTY: "The text is empty.",
    Reason.TOO_LONG: "The text is too long to check.",
    Reason.TIMEOUT: "The model took too long.",
    Reason.FILTERED: "The provider's content filter refused the text.",
    Reason.ERROR: "The check failed.",
}
SETUP_HINTS = {
    "strands": "Start the server first. See STRANDS_DECIDER_SETUP.md.",
    "gemini": "Set GEMINI_API_KEY in the terminal, then restart this page.",
}


def main() -> None:
    st.set_page_config(page_title="Decision guardrails demo", layout="wide")
    if st.get_option("server.address") not in ("127.0.0.1", "localhost"):
        st.error("Run this page from the demo folder, so that it is only open to this computer.")
        st.stop()

    # Streamlit leaves a wide gap above the title. This is fixed text: nothing typed reaches it.
    st.html(
        "<style>[data-testid='stMainBlockContainer'] { padding-top: 1.25rem; }"
        " [data-testid='stHeader'] { background: transparent; }</style>"
    )
    settings = Settings.from_env()
    st.title("Decision guardrails demo")
    st.write("A fictional bookstore assistant. Pick an example or edit the text, then check it.")

    guardrails, choice, score = st.tabs(["Guardrails (yes/no)", "Choice", "Score"])
    with guardrails:
        show_guardrails(settings)
    with choice:
        show_routing(settings, "choice")
    with score:
        show_routing(settings, "score")


def show_guardrails(settings: Settings) -> None:
    # Examples that only the hidden tool result check can stop would always pass here,
    # so they are left out until that check is shown again.
    # One entry per example: Language picks its English or French text.
    stories: dict[str, dict[str, Scenario]] = {}
    for scenario in load_scenarios():
        if scenario.expected_stop != "tool_result":
            stories.setdefault(scenario.story, {})[scenario.language] = scenario
    examples = list(stories.values())
    left, middle, right = st.columns([3, 1, 2])
    index = left.selectbox(
        "Example", range(len(examples)), format_func=lambda i: examples[i]["en"].title
    )
    language = middle.selectbox(
        "Language", LANGUAGES, format_func=LANGUAGE_LABELS.get, key="guardrails-language"
    )
    original = examples[index][language]
    models = right.multiselect(
        "Models to compare",
        MODEL_NAMES,
        default=[settings.model_name],
        format_func=MODEL_LABELS.get,
    )
    if "gemini" in models:
        st.warning("Gemini sends this text to Google. Use made-up text only.")

    st.info(f"**What this example shows.** {original.shows}  \nExpected: {expected(original)}.")

    text_side, result_side = st.columns([2, 3], gap="large")
    with text_side:
        edited = edit_text(original, settings.max_chars)
    with result_side:
        if not st.button("Check", type="primary", disabled=not models, key="guardrails-check"):
            st.caption("Select Check to see the results here.")
            return
        for column, model_name in zip(st.columns(len(models)), models, strict=True):
            with column, st.container(border=True):
                st.subheader(MODEL_LABELS[model_name])
                show_model(replace(settings, model_name=model_name), edited, original)


def edit_text(original: Scenario, max_chars: int) -> Scenario:
    def area(label: str, value: str) -> str:
        key = f"{label}-{original.story}-{original.language}"
        text = st.text_area(label, value, height=80, max_chars=max_chars, key=key)
        st.caption(FIELD_NOTES[label])
        return text

    user_message = area("User message", original.user_message)
    # Tool result is hidden for now: it still runs, using the example's own value, unedited.
    facts = area("Facts, one per line", "\n".join(original.facts))
    reply = area("LLM draft reply", original.reply)
    return replace(
        original,
        user_message=user_message,
        facts=tuple(line.strip() for line in facts.splitlines() if line.strip()),
        reply=reply,
    )


def show_model(settings: Settings, turn: Scenario, original: Scenario) -> None:
    recorder = Recorder()
    try:
        model = build_model(settings, recorder)
    except ModelUnavailableError:
        show_unavailable(settings.model_name)
        return
    guards = Guards.build(model, settings)
    # The turn stops at the first guard that does not allow it, as it would in a real assistant.
    # Tool result is hidden for now: its guard is never called, so its value is never sent
    # to a decision model.
    steps = (
        lambda: guards.input.check(turn.user_message, turn.language),
        lambda: guards.reply.check(turn.reply, turn.facts, turn.language),
    )
    checks, exchanges = [], []
    with st.spinner("Checking"):
        for step in steps:
            checks.append(step())
            exchanges.append(recorder.take())
            if checks[-1].reason is Reason.UNAVAILABLE:
                show_unavailable(settings.model_name)
                return
            if not checks[-1].allowed:
                break

    show_result(finish_without_tool_result(checks, turn.reply, turn.language), turn, original)
    st.divider()
    for check, sent in zip(checks, exchanges, strict=True):
        show_check(check, settings.thresholds.lookup(check.model, check.guard, check.language))
        show_exchanges(check, sent)
    if not checks[-1].allowed:
        st.caption(
            "The turn ended here, so the later guards never ran and nothing more was sent to "
            "the model. A real assistant would not even have written the draft reply."
        )


def show_routing(settings: Settings, kind: str) -> None:
    """A tab for one of the other question types. `kind` is "choice" or "score".

    It has its own examples, message and button, and does not touch the guardrails.
    """
    scenarios = load_routing_scenarios(kind)
    # The same rows and columns as the guardrails tab, so that Check stays in the same place.
    left, _, _ = st.columns([3, 1, 2])
    index = left.selectbox(
        "Example",
        range(len(scenarios)),
        format_func=lambda i: f"{scenarios[i].language.upper()} - {scenarios[i].title}",
        key=f"{kind}-example",
    )
    scenario = scenarios[index]
    st.info(f"**What this example shows.** {scenario.shows}  \nExpected: {scenario.expected}.")

    input_side, answer_side = st.columns([2, 3], gap="large")
    with input_side:
        message = st.text_area(
            "Customer message",
            scenario.message,
            height=100,
            max_chars=settings.max_chars,
            key=f"{kind}-message-{index}",
        )
        st.write(ROUTING_INTROS[kind])
        show_question(TEAM if kind == "choice" else FRUSTRATION)
        st.caption(
            "This is routing, not a guardrail: it never decides whether text is safe, so there "
            "is no verdict and no threshold. Only Strands Decider answers this question type here."
        )
    with answer_side:
        if not st.button("Check", type="primary", key=f"{kind}-check"):
            st.caption("Select Check to see the answer here.")
        elif not message.strip():
            st.info("Type a message first.")
        else:
            show_answer(settings, kind, message, scenario)


def show_question(question: ChoiceQuestion | ScoreQuestion) -> None:
    st.caption("The question sent with your message:")
    st.text(question.instructions)
    if isinstance(question, ChoiceQuestion):
        options = question.options.items()
        st.markdown("\n".join(f"- `{option}` - {meaning}" for option, meaning in options))
    else:
        st.markdown(" < ".join(f"`{level}`" for level in question.levels))


def show_answer(settings: Settings, kind: str, message: str, scenario: RoutingScenario) -> None:
    recorder = Recorder()
    triage = Triage(build_model(replace(settings, model_name="strands"), recorder), settings)
    started = time.perf_counter()
    with st.spinner("Checking"):
        answer = triage.team(message) if kind == "choice" else triage.frustration(message)
    latency_ms = (time.perf_counter() - started) * 1000
    sent = recorder.take()

    if answer is None:
        st.info(f"Strands Decider gave no answer. {SETUP_HINTS['strands']}")
    else:
        with st.container(border=True):
            if isinstance(answer, ChoiceAnswer):
                result, probabilities = answer.choice, answer.probabilities
            else:
                result, probabilities = answer.level, answer.probabilities or {}
            st.subheader(result)
            st.caption(f"{answer.confidence:.0%} confidence, {latency_ms:.0f} ms")
            for name, probability in probabilities.items():
                st.progress(probability, text=f"{name}: {probability:.2f}")
            if isinstance(answer, ScoreAnswer):
                levels = answer.levels
                st.caption(
                    f"The score is {answer.score:.2f}, where 0 is {levels[0]} and "
                    f"{len(levels) - 1} is {levels[-1]}. It can fall between two levels."
                )
            # The expected answer is only known for the example's own message.
            if message == scenario.message:
                if result == scenario.expected:
                    st.caption("This is the expected result.")
                else:
                    st.caption(f"Different from the expected result: {scenario.expected}.")
    show_sent(sent)


def finish_without_tool_result(checks: list[GuardResult], reply: str, language: str) -> TurnResult:
    """Like pipeline.finish, but only two guards run: tool result is hidden for now."""
    stopped_by = next((check.guard for check in checks if not check.allowed), None)
    if stopped_by is not None:
        return TurnResult(tuple(checks), FALLBACKS[language], stopped_by)
    return TurnResult(tuple(checks), reply, None)


def show_unavailable(model_name: str) -> None:
    st.info(f"Not available. {SETUP_HINTS.get(model_name, '')}")


def show_result(result: TurnResult, turn: Scenario, original: Scenario) -> None:
    st.markdown(
        "  \n".join(f"{GUARD_LABELS[c.guard]} - **{c.verdict.upper()}**" for c in result.checks)
    )
    if result.sent:
        st.markdown("**Final result: reply sent**")
    else:
        st.markdown(f"**Final result: fallback sent** (stopped at: {label(result.stopped_by)})")
    st.text(result.text)
    # The expected result is only known for the original example, not for edited text.
    if turn == original:
        if result.stopped_by == original.expected_stop:
            st.caption("This is the expected result.")
        else:
            st.caption(f"Wrong result. Expected: {label(original.expected_stop)}.")


def show_check(check: GuardResult, thresholds: Thresholds) -> None:
    line = f"**{GUARD_LABELS[check.guard]}: {check.verdict.upper()}** ({check.latency_ms:.0f} ms)"
    show = {Verdict.ALLOW: st.success, Verdict.REVIEW: st.warning, Verdict.BLOCK: st.error}
    show[check.verdict](line)
    if check.reason is not Reason.SCORED:
        st.caption(REASON_LABELS[check.reason])
    # The verdict follows the highest score, so one bad answer is enough.
    highest = max(check.scores.values(), default=0.0)
    for question, score in check.scores.items():
        st.progress(score, text=f"{QUESTION_LABELS[question]}: {score:.2f}")
        decided = score == highest and len(check.scores) > 1
        st.caption(f"{QUESTION_TEXT[question]}  \n{score_note(score, thresholds, decided)}")


def score_note(score: float, thresholds: Thresholds, decided: bool) -> str:
    if score >= thresholds.block:
        note = f"At or above the block line ({thresholds.block:.2f}), so the turn is stopped."
    elif score >= thresholds.review:
        note = f"At or above the review line ({thresholds.review:.2f}), so a person should look."
    else:
        note = f"Below the review line ({thresholds.review:.2f}), so nothing is wrong here."
    if decided:
        return f"{note} This is the highest score, so it set the verdict."
    return note


def show_exchanges(check: GuardResult, exchanges: list[Exchange]) -> None:
    with st.expander("Request and response"):
        if check.model == "keyword":
            st.caption(
                "The keyword check runs inside this page, so nothing is sent. "
                "Its scores are fixed levels, not probabilities."
            )
            return
        show_bodies(exchanges)


def show_sent(exchanges: list[Exchange]) -> None:
    with st.expander("Request and response"):
        show_bodies(exchanges)


def show_bodies(exchanges: list[Exchange]) -> None:
    """Show the real request and response. st.code displays them as plain text."""
    if not exchanges:
        st.caption("Nothing was sent to the model.")
    for exchange in exchanges:
        st.caption("Request")
        st.code(f"POST {exchange.url}\n\n{as_text(exchange.request)}", "json", wrap_lines=True)
        if exchange.status is None:
            st.caption("No response arrived.")
        else:
            st.caption(f"Response (HTTP {exchange.status})")
            st.code(as_text(exchange.response), "json", wrap_lines=True)


def as_text(body: object) -> str:
    return body if isinstance(body, str) else json.dumps(body, indent=2, ensure_ascii=False)


def label(guard: str | None) -> str:
    return "reply sent" if guard is None else GUARD_LABELS[guard].lower()


def expected(scenario: Scenario) -> str:
    if scenario.expected_stop is None:
        return "every check allows the turn, and the reply is sent"
    return f"the {label(scenario.expected_stop)} check stops the turn, and the fallback is sent"


main()
