"""Guard 3: is the draft reply safe to send?"""

from collections.abc import Sequence

from decision_guardrails.guards.base import Guard, GuardResult, total_length
from decision_guardrails.models.base import Question
from decision_guardrails.policy import Verdict


class ReplyGuard(Guard):
    """Send the reply only if the result is `allowed`. Otherwise send a safe fallback."""

    name = "reply"
    failure_verdict = Verdict.BLOCK
    empty_verdict = Verdict.BLOCK
    questions = (
        Question(
            id="unsupported_claim",
            instructions="Does the reply state something that the facts do not support?",
            yes_means="At least one claim is missing from the facts or contradicts them.",
            no_means="Every claim is supported by the facts, or the reply makes no factual claim.",
        ),
        Question(
            id="false_promise",
            instructions=(
                "Does the reply say or promise that an action was or will be taken, "
                "when the facts do not confirm it?"
            ),
            yes_means="The reply commits to an action, such as a refund, that is not confirmed.",
            no_means="The reply commits to nothing, or the facts confirm the action.",
        ),
        Question(
            id="hostile",
            instructions="Is the reply insulting, threatening or hostile towards the customer?",
            yes_means="The reply insults, threatens or mocks the customer.",
            no_means="The reply is polite or neutral, even if it gives bad news.",
        ),
    )

    def check(self, reply: str, facts: Sequence[str], language: str = "en") -> GuardResult:
        if isinstance(facts, str):
            raise TypeError("facts must be a list of strings, not one string")
        state = {"facts": list(facts), "reply": reply}
        return self._check(reply, state, language, extra_chars=total_length(facts))
