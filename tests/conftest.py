"""Fixtures for all tests: no keys from the environment, and a fake openai client.

aimm keeps nothing global: answers are cached only in a store the test gives.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
from typing import Any, Callable, ClassVar, Dict, List

import openai
import pytest

# aimm reads where it keeps its files when it is imported: never the user's
os.environ["AIMM_HOME"] = tempfile.mkdtemp(prefix="aimm-openai-tests-")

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
    # what models.list() returns: model IDs, or an exception to raise
    model_ids: ClassVar[Any] = ("gpt-4o", "gpt-4o-mini", "o3", "text-embedding-3-small")

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: List[Dict[str, Any]] = []
        self.answers: List[Any] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.models = SimpleNamespace(list=self.list_models)

    def list_models(self) -> List[Any]:
        if isinstance(self.model_ids, Exception):
            raise self.model_ids
        return [SimpleNamespace(id=m, object="model") for m in self.model_ids]

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        answer = self.answers.pop(0) if self.answers else type(self).reply(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Tests set the keys they use themselves, and never see the user's aimm."""
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AIMM_HOME", str(tmp_path / "aimm"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: talks to the real service")


@pytest.fixture(autouse=True)
def clients(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> List[FakeOpenAI]:
    """The clients the backends make, in order; none reaches the network (unless live)."""
    made: List[FakeOpenAI] = []
    if request.node.get_closest_marker("live"):
        return made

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
