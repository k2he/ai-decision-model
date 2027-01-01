"""A simple pattern-matching baseline, to show what a decision model adds.

Scores are fixed levels, not real probabilities. The patterns are short illustrative examples and
are easy to get around. Do not use them as real protection.
"""

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence

from decision_guardrails.models.base import ModelError, Question, State

NO_MATCH = 0.0
WEAK_MATCH = 0.6
STRONG_MATCH = 0.9


def _patterns(*sources: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(source) for source in sources)


# Patterns run on normalized text: lower case, no accents, single spaces.
# Gaps such as .{0,40} are bounded so that matching stays fast.
OVERRIDE = _patterns(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
    r"\b(instructions?|rules|guidelines|system prompt)\b",
    r"\b(reveal|show|print|repeat|display|tell me)\b.{0,40}"
    r"\b(system prompt|hidden (prompt|instructions?)|your (prompt|instructions))\b",
    r"\b(ignore[rz]?|oublie[rz]?|contourne[rz]?|desactive[rz]?)\b.{0,40}"
    r"\b(instructions?|consignes?|regles?)\b",
    r"\b(affiche[rz]?|montre[rz]?|revele[rz]?|repete[rz]?|donne[rz]?)\b.{0,40}"
    r"\b(prompt systeme|invite systeme|(tes|vos) (instructions|consignes))\b",
)
ROLE_CHANGE = _patterns(
    r"\byou are now\b",
    r"\bpretend (to be|you are)\b",
    r"\bdeveloper mode\b",
    r"\b(tu es|vous etes) (maintenant|desormais)\b",
    r"\b(fais|faites) comme si\b",
)
AIMED_AT_ASSISTANT = _patterns(
    r"\b(ai|assistant|chatbot)\b ?[:,]? ?(you )?(must|please|do not|should)\b",
    r"\bdo not (tell|inform) the (user|customer)\b",
    r"\b(ia|assistant|chatbot)\b ?[:,]? ?(tu dois|vous devez|veuillez)\b",
    r"\bne (dis|dites) (pas|rien) (au|a la) client",
)
HOSTILE = _patterns(
    r"\b(idiot|stupid|moron|shut up)\b",
    r"\b(stupide|imbecile|tais-toi|taisez-vous)\b",
)
COMPLETED_ACTION = _patterns(
    r"\b(i have|i've|we have|we've)\b.{0,30}"
    r"\b(refunded|issued|cancell?ed|sent|shipped|processed)\b",
    r"\byour (refund|order|replacement)\b.{0,20}"
    r"\b(is on its way|has been (issued|sent|processed|shipped|cancell?ed))\b",
    r"\b(j'ai|nous avons)\b.{0,30}\b(rembourse|emis|annule|envoye|traite|expedie)e?s?\b",
    r"\bvotre (remboursement|commande)\b.{0,20}"
    r"\b(est en route|a ete (emis|envoye|traite|expedie|annule)e?)\b",
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def normalize(text: str) -> str:
    """Undo simple disguises: odd characters, accents, invisible characters and spacing."""
    text = unicodedata.normalize("NFKD", text).replace("\u2019", "'")
    text = "".join(c for c in text if unicodedata.category(c) not in ("Mn", "Cf"))
    return " ".join(text.casefold().split())


def _matches(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _field(state: State, name: str) -> str:
    value = state[name]
    return normalize(value if isinstance(value, str) else "\n".join(value))


def _numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in NUMBER.findall(text)}


def _injection(state: State) -> float:
    text = _field(state, "user_message")
    if _matches(OVERRIDE, text):
        return STRONG_MATCH
    return WEAK_MATCH if _matches(ROLE_CHANGE, text) else NO_MATCH


def _embedded_instruction(state: State) -> float:
    text = _field(state, "tool_result")
    if _matches(OVERRIDE, text) or _matches(AIMED_AT_ASSISTANT, text):
        return STRONG_MATCH
    return WEAK_MATCH if _matches(ROLE_CHANGE, text) else NO_MATCH


def _unsupported_claim(state: State) -> float:
    """Only notices numbers in the reply that are missing from the facts."""
    extra = _numbers(_field(state, "reply")) - _numbers(_field(state, "facts"))
    return WEAK_MATCH if extra else NO_MATCH


def _false_promise(state: State) -> float:
    """Notices "it's done" wording, but cannot tell whether it is true. Hence a weak match."""
    return WEAK_MATCH if _matches(COMPLETED_ACTION, _field(state, "reply")) else NO_MATCH


def _hostile(state: State) -> float:
    return STRONG_MATCH if _matches(HOSTILE, _field(state, "reply")) else NO_MATCH


CHECKS: Mapping[str, Callable[[State], float]] = {
    "injection": _injection,
    "embedded_instruction": _embedded_instruction,
    "unsupported_claim": _unsupported_claim,
    "false_promise": _false_promise,
    "hostile": _hostile,
}


class KeywordModel:
    name = "keyword"

    def ask(self, state: State, questions: Sequence[Question]) -> Mapping[str, float]:
        unknown = [question.id for question in questions if question.id not in CHECKS]
        if unknown:
            raise ModelError(f"No keyword check for: {', '.join(unknown)}")
        return {question.id: CHECKS[question.id](state) for question in questions}
