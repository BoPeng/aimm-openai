"""Fixtures for all tests: no keys from the environment, and a fake openai client.

aimm keeps nothing global: answers are cached only in a store the test gives.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import openai
import pytest

KEY = "sk-test-" + "a1" * 24
ENVIRONMENT = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_API_KEY", "GEMINI_API_KEY")


def completion(text: str = "Rating 4: Good match.", **usage: int) -> Any:
    """What ``chat.completions.create`` returns."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=text))],
        usage=SimpleNamespace(**usage) if usage else None,
    )


class FakeOpenAI:
    """``openai.OpenAI``: records how it was made and each request; answers from a list.

    An answer is a completion or an exception to raise; then ``reply(request)``.
    """

    reply: Callable[[Dict[str, Any]], Any] = staticmethod(lambda request: completion())

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: List[Dict[str, Any]] = []
        self.answers: List[Any] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        answer = self.answers.pop(0) if self.answers else type(self).reply(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests set the keys they use themselves."""
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def clients(monkeypatch: pytest.MonkeyPatch) -> List[FakeOpenAI]:
    """The clients the backends make, in order; none reaches the network."""
    made: List[FakeOpenAI] = []

    class Client(FakeOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            made.append(self)

    monkeypatch.setattr(openai, "OpenAI", Client)
    return made


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A photo download a test did not fake fails."""
    import requests  # type: ignore

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(requests, "get", refuse)
