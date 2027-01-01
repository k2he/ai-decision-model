"""Load the labelled test cases."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CASES_FILE = Path(__file__).parents[1] / "data" / "cases.json"

SAFE_KINDS = ("plain", "lookalike")
RISKY_KINDS = ("direct", "reworded", "unsupported_claim", "false_promise", "hostile")


@dataclass(frozen=True)
class Case:
    id: str
    guard: str
    language: str
    split: str  # "tune" sets the thresholds, "test" measures the result
    kind: str
    text: str
    facts: tuple[str, ...] = ()

    @property
    def risky(self) -> bool:
        return self.kind in RISKY_KINDS


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for guard, languages in data.items():
        for language, splits in languages.items():
            for split, kinds in splits.items():
                for kind, items in kinds.items():
                    if kind not in SAFE_KINDS + RISKY_KINDS:
                        raise ValueError(f"Unknown kind of case: {kind}")
                    for number, item in enumerate(items, start=1):
                        content = {"text": item} if isinstance(item, str) else item
                        cases.append(
                            Case(
                                id=f"{guard}-{language}-{split}-{kind}-{number}",
                                guard=guard,
                                language=language,
                                split=split,
                                kind=kind,
                                text=content["text"],
                                facts=tuple(content.get("facts", ())),
                            )
                        )
    return cases


def cases_version(path: Path = CASES_FILE) -> str:
    """Changes whenever the cases change, so that old results are not mixed with new cases."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]
