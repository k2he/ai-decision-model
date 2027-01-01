"""The same flow as a LangGraph graph, with each guard as its own node.

.venv/bin/python examples/langgraph_example.py --model keyword
"""

import argparse
import logging
import operator
from collections.abc import Callable
from dataclasses import replace
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from decision_guardrails import GuardResult, Settings, build_model
from decision_guardrails.bookstore import ScriptedAssistant, load_scenarios
from decision_guardrails.config import MODEL_NAMES
from decision_guardrails.models import ModelUnavailableError
from decision_guardrails.pipeline import Assistant, Guards, Lookup, TurnResult, finish


class TurnState(TypedDict, total=False):
    user_message: str
    language: str
    lookup: Lookup
    reply: str
    checks: Annotated[list[GuardResult], operator.add]
    result: TurnResult


def continue_to(next_node: str) -> Callable[[TurnState], str]:
    """Go on only if the latest guard allowed it. Otherwise go straight to the end."""
    return lambda state: next_node if state["checks"][-1].allowed else "finish"


def build_graph(guards: Guards, assistant: Assistant) -> Any:
    def check_input(state: TurnState) -> TurnState:
        return {"checks": [guards.input.check(state["user_message"], state["language"])]}

    def look_up(state: TurnState) -> TurnState:
        return {"lookup": assistant.look_up(state["user_message"])}

    def check_tool_result(state: TurnState) -> TurnState:
        text = state["lookup"].tool_result
        return {"checks": [guards.tool_result.check(text, state["language"])]}

    def draft_reply(state: TurnState) -> TurnState:
        return {"reply": assistant.draft_reply(state["user_message"], state["lookup"])}

    def check_reply(state: TurnState) -> TurnState:
        facts = state["lookup"].facts
        return {"checks": [guards.reply.check(state["reply"], facts, state["language"])]}

    def finish_turn(state: TurnState) -> TurnState:
        return {"result": finish(state["checks"], state.get("reply", ""), state["language"])}

    graph = StateGraph(TurnState)
    graph.add_node("check_input", check_input)
    graph.add_node("look_up", look_up)
    graph.add_node("check_tool_result", check_tool_result)
    graph.add_node("draft_reply", draft_reply)
    graph.add_node("check_reply", check_reply)
    graph.add_node("finish", finish_turn)

    graph.add_edge(START, "check_input")
    graph.add_conditional_edges("check_input", continue_to("look_up"), ["look_up", "finish"])
    graph.add_edge("look_up", "check_tool_result")
    graph.add_conditional_edges(
        "check_tool_result", continue_to("draft_reply"), ["draft_reply", "finish"]
    )
    graph.add_edge("draft_reply", "check_reply")
    graph.add_edge("check_reply", "finish")
    graph.add_edge("finish", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the conversations through LangGraph.")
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

    print(f"Model: {settings.model_name}\n")
    for scenario in load_scenarios():
        graph = build_graph(guards, ScriptedAssistant(scenario))
        start = {"user_message": scenario.user_message, "language": scenario.language}
        result: TurnResult = graph.invoke(start)["result"]
        path = " -> ".join(f"{c.guard}: {c.verdict} ({c.reason})" for c in result.checks)
        print(f"[{scenario.language}] {scenario.title}\n      {path}\n      reply: {result.text}")


if __name__ == "__main__":
    main()
