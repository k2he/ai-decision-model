"""Settings from environment variables, and thresholds from a TOML file."""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_guardrails.policy import Thresholds

LANGUAGES = ("en", "fr")
MODEL_NAMES = ("strands", "gemini", "keyword")
THRESHOLDS_FILE = Path(__file__).with_name("thresholds.toml")


@dataclass(frozen=True)
class ThresholdTable:
    default: Thresholds
    specific: Mapping[tuple[str, str, str], Thresholds] = field(default_factory=dict)

    def lookup(self, model: str, guard: str, language: str) -> Thresholds:
        return self.specific.get((model, guard, language), self.default)

    @classmethod
    def load(cls, path: Path = THRESHOLDS_FILE) -> "ThresholdTable":
        with path.open("rb") as file:
            data: dict[str, Any] = tomllib.load(file)
        default = Thresholds(**data.pop("default"))
        specific = {
            (model, guard, language): Thresholds(**values)
            for model, guards in data.items()
            for guard, languages in guards.items()
            for language, values in languages.items()
        }
        return cls(default=default, specific=specific)


@dataclass(frozen=True)
class Settings:
    model_name: str = "strands"
    max_chars: int = 4000
    timeout_seconds: float = 10.0
    strands_url: str = "http://127.0.0.1:8000"
    # Hidden from repr so that printing or logging the settings cannot leak it.
    gemini_api_key: str | None = field(default=None, repr=False)
    thresholds: ThresholdTable = field(default_factory=ThresholdTable.load)

    def __post_init__(self) -> None:
        if self.model_name not in MODEL_NAMES:
            raise ValueError(f"DECISION_MODEL must be one of: {', '.join(MODEL_NAMES)}")
        if self.max_chars < 1:
            raise ValueError("DECISION_MAX_CHARS must be at least 1")
        if not 0 < self.timeout_seconds <= 300:
            raise ValueError("DECISION_TIMEOUT_SECONDS must be above 0 and at most 300")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        try:
            max_chars = int(env.get("DECISION_MAX_CHARS", "4000"))
        except ValueError:
            raise ValueError("DECISION_MAX_CHARS must be a whole number") from None
        try:
            timeout_seconds = float(env.get("DECISION_TIMEOUT_SECONDS", "10"))
        except ValueError:
            raise ValueError("DECISION_TIMEOUT_SECONDS must be a number") from None
        return cls(
            model_name=env.get("DECISION_MODEL", "strands").strip().lower(),
            max_chars=max_chars,
            timeout_seconds=timeout_seconds,
            strands_url=env.get("STRANDS_URL", "http://127.0.0.1:8000").strip(),
            gemini_api_key=env.get("GEMINI_API_KEY", "").strip() or None,
        )
