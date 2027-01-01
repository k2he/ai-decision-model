"""Keep what was sent to a model and what came back, so that the demo page can show it.

Recordings contain the checked text. Use them only for display, and never log them.
Headers are not recorded, because they can contain an API key.
"""

import json
from dataclasses import dataclass, replace
from typing import Any

import httpx


@dataclass(frozen=True)
class Exchange:
    url: str
    request: Any
    status: int | None = None  # None if no response arrived
    response: Any = None


class Recorder:
    def __init__(self) -> None:
        self._exchanges: list[Exchange] = []

    def hooks(self) -> dict[str, list[Any]]:
        """Hooks for an httpx client."""
        return {"request": [self._on_request], "response": [self._on_response]}

    def take(self) -> list[Exchange]:
        """Return the recordings so far and start again."""
        taken, self._exchanges = self._exchanges, []
        return taken

    def _on_request(self, request: httpx.Request) -> None:
        url = str(request.url.copy_with(query=None))
        self._exchanges.append(Exchange(url, _parse(request.read())))

    def _on_response(self, response: httpx.Response) -> None:
        self._exchanges[-1] = replace(
            self._exchanges[-1], status=response.status_code, response=_parse(response.read())
        )


def _parse(body: bytes) -> Any:
    try:
        return json.loads(body)
    except ValueError:
        return body.decode("utf-8", errors="replace")
