"""Gemini Decision 2, through the Gemini API. The checked text is sent to Google."""

import json
from collections.abc import Mapping, Sequence

import httpx

from decision_guardrails.models.base import (
    ModelError,
    ModelFilteredError,
    ModelTimeoutError,
    ModelUnavailableError,
    Question,
    State,
)
from decision_guardrails.models.recorder import Recorder

MODEL_ID = "gemini-decision-2"


class GeminiModel:
    name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        timeout_seconds: float,
        *,
        transport: httpx.BaseTransport | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        if not api_key:
            raise ModelUnavailableError("Set GEMINI_API_KEY to use Gemini")
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ModelUnavailableError("Install the 'gemini' extra to use Gemini") from None
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=int(timeout_seconds * 1000),
                # The SDK retries by default, which would run far past the time limit.
                retry_options=types.HttpRetryOptions(attempts=1),
                httpx_client=httpx.Client(
                    transport=transport, event_hooks=recorder.hooks() if recorder else None
                ),
            ),
        )

    def ask(self, state: State, questions: Sequence[Question]) -> Mapping[str, float]:
        # Errors are raised "from None" because the originals can hold the checked text.
        try:
            response = self._client.decisions.create(
                model=MODEL_ID,
                input=json.dumps(state, ensure_ascii=False),
                questions={
                    question.id: {
                        "type": "noul",
                        "instructions": question.instructions,
                        "criteria": {
                            "true_description": question.yes_means,
                            "false_description": question.no_means,
                        },
                    }
                    for question in questions
                },
            )
        except Exception as error:  # The SDK has no public base class for these errors.
            if isinstance(error.__cause__, httpx.TimeoutException):
                raise ModelTimeoutError("Gemini took too long") from None
            status = getattr(error, "status_code", None)
            detail = f"HTTP {status}" if status else type(error).__name__
            raise ModelError(f"Gemini request failed: {detail}") from None

        # A filtered input is a normal response without answers, so check this first.
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            raise ModelFilteredError("Gemini's content filter refused the text")
        answers = response.answers or {}
        try:
            return {question.id: answers[question.id].noul for question in questions}
        except (KeyError, AttributeError):
            raise ModelError("Gemini returned an unexpected response") from None
