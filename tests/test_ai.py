"""OpenAI and the OpenAI-compatible services: [ai.*] sections, and requests (faked)."""

from __future__ import annotations

import base64
import importlib.metadata
import subprocess
import sys
from typing import Any, List

import httpx2
import openai
import pytest
from aimm_core import ai as core_ai
from aimm_core.ai import (
    EVALUATE_SYSTEM,
    IMAGE_NOTE,
    SUMMARY_SYSTEM,
    SUMMARY_TIMEOUT,
    ListingImage,
    ai_backend_class,
    ai_section,
    retry_after,
    supported_ai_backends,
)
from aimm_core.marketplaces.base import ItemConfig, MarketplaceConfig
from aimm_core.testing import demo_listing

from aimm_openai import (
    DeepSeekBackend,
    GeminiBackend,
    OpenAIBackend,
    OpenAIConfig,
    RequestError,
)
from aimm_openai.ai import DEFAULT_TIMEOUT
from tests.conftest import KEY, FakeOpenAI, completion

URL = "https://api.openai.com/v1/chat/completions"
PHOTO = ListingImage("image/jpeg", base64.b64encode(b"jpeg").decode())


def backend(name: str = "openai", **values: Any) -> core_ai.AIBackend:
    config = ai_section(name, values)
    return ai_backend_class(config)(config)


def status_error(cls: Any, status: int, message: str, **headers: str) -> Exception:
    """An error of the openai package for a response with ``status``."""
    response = httpx2.Response(
        status, headers=headers, request=httpx2.Request("POST", URL), json={"error": message}
    )
    return cls(f"Error code: {status} - {message}", response=response, body=None)


# ------------------------------------------------------------------------------ sections


def test_the_providers_are_registered() -> None:
    assert supported_ai_backends["openai"] is OpenAIBackend
    assert supported_ai_backends["deepseek"] is DeepSeekBackend
    assert supported_ai_backends["gemini"] is GeminiBackend
    # Ollama is a plugin of its own, aimm-ollama
    plugin = importlib.metadata.distribution("aimm-openai").entry_points
    assert {e.name for e in plugin if e.group == "aimm_core.ai"} == {
        "openai",
        "deepseek",
        "gemini",
    }


@pytest.mark.parametrize(
    ("name", "env", "cls", "model", "base_url"),
    [
        ("openai", "OPENAI_API_KEY", OpenAIBackend, "gpt-4o", None),
        (
            "deepseek",
            "DEEPSEEK_API_KEY",
            DeepSeekBackend,
            "deepseek-chat",
            "https://api.deepseek.com",
        ),
        (
            "gemini",
            "GEMINI_API_KEY",
            GeminiBackend,
            "gemini-2.5-flash",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    ],
)
def test_a_section_by_name_reads_its_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    clients: List[FakeOpenAI],
    name: str,
    env: str,
    cls: Any,
    model: str,
    base_url: str | None,
) -> None:
    monkeypatch.setenv(env, KEY)
    config = ai_section(name, {})
    assert (config.provider, config.api_key) == (name, KEY)
    ai = ai_backend_class(config)(config)
    assert type(ai) is cls and ai.model == model
    ai.connect()
    (client,) = clients
    assert client.kwargs["api_key"] == KEY
    assert client.kwargs["base_url"] == base_url
    # every request goes through aimm's retries
    assert client.kwargs["max_retries"] == 0
    # one client, until a failed request drops it
    ai.connect()
    assert len(clients) == 1


@pytest.mark.parametrize(
    ("name", "env"),
    [("openai", "OPENAI_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY"), ("gemini", "GEMINI_API_KEY")],
)
def test_a_key_is_required(name: str, env: str) -> None:
    with pytest.raises(ValueError, match=rf"requires a string api_key.*{env}"):
        ai_section(name, {})
    # unless the section is disabled
    assert ai_section(name, {"enabled": False}).api_key is None


def test_a_sections_own_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    assert ai_section("openai", {"api_key": " sk-own "}).api_key == "sk-own"


def test_provider_selects_the_service() -> None:
    config = ai_section("cheap", {"provider": "DeepSeek", "api_key": KEY, "model": "deepseek-r"})
    assert config.provider == "deepseek" and ai_backend_class(config) is DeepSeekBackend


def test_an_openai_compatible_server(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    # the key in the environment is OpenAI's: it is not sent to another server
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    ai = backend("local", provider="openai", base_url="http://localhost:8000/v1", model="qwen3")
    assert isinstance(ai.config, OpenAIConfig) and ai.config.api_key is None
    ai.connect()
    assert clients[0].kwargs["base_url"] == "http://localhost:8000/v1"
    assert clients[0].kwargs["api_key"] == "unused"
    ai.complete("system", "prompt")
    assert clients[0].requests[0]["model"] == "qwen3"
    # with a key of its own
    backend("local", provider="openai", base_url="http://x/v1", api_key="own").connect()
    assert clients[1].kwargs["api_key"] == "own"


def test_image_detail_is_checked() -> None:
    with pytest.raises(ValueError, match="image_detail"):
        ai_section("openai", {"api_key": KEY, "image_detail": "medium"})
    # an option of another provider is not one of this provider
    with pytest.raises(ValueError, match="no option temperature"):
        ai_section("openai", {"api_key": KEY, "temperature": 0.1})


def test_hooks() -> None:
    assert OpenAIBackend.starter_config() == (
        '[ai.openai]\n# api_key = "${OPENAI_API_KEY}"\nmodel = "gpt-4o"\n'
    )
    assert DeepSeekBackend.starter_config("cheap").startswith("[ai.cheap]\n")
    assert "${DEEPSEEK_API_KEY}" in DeepSeekBackend.starter_config()
    assert "GEMINI_API_KEY" in GeminiBackend.option_help()["api_key"]
    assert {b.display_name for b in (OpenAIBackend, GeminiBackend)} == {"OpenAI", "Google Gemini"}


def test_importing_the_plugin_does_not_load_openai() -> None:
    code = (
        "import sys, aimm_openai\n"
        "from aimm_core.ai import supported_ai_backends\n"
        "assert 'openai' in supported_ai_backends\n"
        "print('openai' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------------------ requests


def test_a_request(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    assert ai.complete("system", "prompt", timeout=30) == "Rating 4: Good match."
    (request,) = clients[0].requests
    assert request == {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "prompt"},
        ],
        "stream": False,
        "timeout": 30,
    }
    ai.complete("system", "prompt")
    assert clients[0].requests[1]["timeout"] == DEFAULT_TIMEOUT


def test_a_request_with_the_photo(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY, image_detail="high")
    ai.connect()
    ai.complete("system", "prompt", PHOTO)
    content = clients[0].requests[0]["messages"][1]["content"]
    assert content == [
        {"type": "text", "text": "prompt"},
        {"type": "image_url", "image_url": {"url": PHOTO.data_url, "detail": "high"}},
    ]


def test_a_request_with_several_photos(clients: List[FakeOpenAI]) -> None:
    other = ListingImage("image/jpeg", base64.b64encode(b"second").decode())
    ai = backend(api_key=KEY)
    ai.connect()
    ai.complete("system", "prompt", PHOTO, images=[other])
    content = clients[0].requests[0]["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]
    assert [part["image_url"]["url"] for part in content[1:]] == [PHOTO.data_url, other.data_url]


def test_use_images_a_number_sends_that_many_photos(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    ai = backend(api_key=KEY, use_images=2)
    listing = demo_listing("1", "Trek", image="https://demo.example/1.jpg")
    listing.images = [f"https://demo.example/{i}.jpg" for i in (1, 2, 3)]
    ai.evaluate(listing, ITEM, MARKET)
    content = clients[0].requests[0]["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]


def test_token_usage_is_reported(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [completion(prompt_tokens=120, completion_tokens=30), completion()]
    ai.complete("system", "prompt")
    assert ai.last_usage == (120, 30)


def test_an_answer_without_choices(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [completion()]
    clients[0].answers[0].choices = []
    with pytest.raises(RuntimeError, match="returned no answer"):
        ai.complete("system", "prompt")


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (
            status_error(openai.AuthenticationError, 401, f"Incorrect API key provided: {KEY}"),
            "OpenAI returned 401: Error code: 401 - Incorrect API key provided: <redacted>",
        ),
        (
            openai.APIConnectionError(request=httpx2.Request("POST", URL)),
            "OpenAI failed (APIConnectionError): Connection error.",
        ),
        (ValueError(f"bad {KEY}"), "OpenAI failed (ValueError): bad <redacted>"),
    ],
)
def test_errors_never_show_the_key(
    clients: List[FakeOpenAI], error: Exception, detail: str
) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [error]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert str(raised.value) == detail and KEY not in str(raised.value)
    # nor does the error it replaces show in a traceback
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_a_rate_limited_request_says_how_long_to_wait(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [
        status_error(openai.RateLimitError, 429, "slow down", **{"retry-after": "12"})
    ]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert raised.value.status_code == 429 and retry_after(raised.value) == 12


# ----------------------------------------------------------- through aimm's AI layer


ITEM = ItemConfig(name="bike", search_phrases=["road bike"])
MARKET = MarketplaceConfig(name="home")


def test_evaluate(clients: List[FakeOpenAI]) -> None:
    ai = backend("deepseek", api_key=KEY)
    res = ai.evaluate(demo_listing("1", "Trek road bike"), ITEM, MARKET)
    assert (res.score, res.comment, res.name) == (4, "Good match.", "deepseek")
    (request,) = clients[0].requests
    assert request["model"] == "deepseek-chat"
    assert request["messages"][0] == {"role": "system", "content": EVALUATE_SYSTEM}
    assert "Trek road bike" in request["messages"][1]["content"]


def test_evaluate_sends_the_photo(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    ai = backend(api_key=KEY)
    ai.evaluate(demo_listing("1", "Trek", image="https://demo.example/1.jpg"), ITEM, MARKET)
    text, photo = clients[0].requests[0]["messages"][1]["content"]
    assert IMAGE_NOTE in text["text"]
    assert photo["image_url"] == {"url": PHOTO.data_url, "detail": "low"}


def test_evaluate_retries_after_a_rate_limit(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: List[float] = []
    monkeypatch.setattr(core_ai.time, "sleep", sleeps.append)
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [status_error(openai.RateLimitError, 429, "slow", **{"retry-after": "3"})]
    res = ai.evaluate(demo_listing("1", "Trek"), ITEM, MARKET)
    assert res.score == 4 and sleeps == [3]
    # a failed request makes a new client
    assert len(clients) == 2


def test_summarize(clients: List[FakeOpenAI]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [completion("  The Trek looks good.  ")]
    assert ai.summarize("Summarize the day") == "The Trek looks good."
    request = clients[0].requests[0]
    assert request["messages"][0] == {"role": "system", "content": SUMMARY_SYSTEM}
    assert request["timeout"] == SUMMARY_TIMEOUT
