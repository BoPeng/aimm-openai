"""What the services add to the configure chat: list_models (faked) and their playbooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import httpx2
import openai
import pytest

from aimm_openai import DeepSeekBackend, GeminiBackend, OpenAIBackend
from tests.conftest import KEY, FakeOpenAI


def run(cls: Any, section: Dict[str, Any], **args: Any) -> Dict[str, Any]:
    (tool,) = cls.configure_tools(cls.provider)
    return tool["run"](section, **args)


def test_each_service_has_list_models() -> None:
    for cls in (OpenAIBackend, DeepSeekBackend, GeminiBackend):
        (tool,) = cls.configure_tools(cls.provider)
        assert tool["name"] == "list_models" and set(tool["args"]) == {"match"}
        assert cls.display_name in tool["help"] and not tool.get("confirm")


def test_list_models_with_the_key_of_the_environment(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    result = run(OpenAIBackend, {})
    assert result == {
        "service": "OpenAI",
        "models": ["gpt-4o", "gpt-4o-mini", "o3", "text-embedding-3-small"],
        "default_model": "gpt-4o",
    }
    (client,) = clients
    assert client.kwargs["api_key"] == KEY and client.kwargs["base_url"] is None
    assert client.kwargs["max_retries"] == 0
    assert run(OpenAIBackend, {}, match="MINI")["models"] == ["gpt-4o-mini"]


@pytest.mark.parametrize(
    ("cls", "env", "base_url"),
    [
        (DeepSeekBackend, "DEEPSEEK_API_KEY", "https://api.deepseek.com"),
        (
            GeminiBackend,
            "GEMINI_API_KEY",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    ],
)
def test_list_models_of_each_service(
    monkeypatch: pytest.MonkeyPatch,
    clients: List[FakeOpenAI],
    cls: Any,
    env: str,
    base_url: str,
) -> None:
    monkeypatch.setenv(env, KEY)
    monkeypatch.setattr(FakeOpenAI, "model_ids", ["models/gemini-2.5-flash", "deepseek-chat"])
    result = run(cls, {})
    # Gemini lists models/<name>: the section sets <name>
    assert result["models"] == ["deepseek-chat", "gemini-2.5-flash"]
    assert result["base_url"] == base_url == clients[0].kwargs["base_url"]
    assert clients[0].kwargs["api_key"] == KEY


def test_the_sections_key_wins(monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    run(OpenAIBackend, {"api_key": " sk-own "})
    assert clients[0].kwargs["api_key"] == "sk-own"


def test_a_key_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="set the environment variable GEMINI_API_KEY"):
        run(GeminiBackend, {})


def test_an_openai_compatible_server(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    # OpenAI's key is not sent to another server
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    result = run(OpenAIBackend, {"base_url": "http://localhost:8000/v1"})
    assert result["base_url"] == "http://localhost:8000/v1"
    assert clients[0].kwargs["api_key"] == "unused"
    run(OpenAIBackend, {"base_url": "http://x/v1", "api_key": "own"})
    assert clients[1].kwargs["api_key"] == "own"


def test_errors_never_show_the_key(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    response = httpx2.Response(
        401, request=httpx2.Request("GET", "https://api.openai.com/v1/models"), json={}
    )
    error = openai.AuthenticationError(f"Incorrect API key {KEY}", response=response, body=None)
    monkeypatch.setattr(FakeOpenAI, "model_ids", error)
    with pytest.raises(RuntimeError, match="OpenAI returned 401") as raised:
        run(OpenAIBackend, {"api_key": KEY})
    assert KEY not in str(raised.value) and raised.value.__cause__ is None


def test_a_long_list_is_cut(monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]) -> None:
    monkeypatch.setattr(FakeOpenAI, "model_ids", [f"m{i:03}" for i in range(200)])
    result = run(OpenAIBackend, {"api_key": KEY})
    assert len(result["models"]) == 150 and result["more"].startswith("50 more")


def test_the_playbooks() -> None:
    assert "https://platform.openai.com/api-keys" in OpenAIBackend.playbook("ai")
    assert "OPENAI_API_KEY" in OpenAIBackend.playbook("ai")
    assert "aimm-ollama" in OpenAIBackend.playbook("ai")
    assert "DEEPSEEK_API_KEY" in DeepSeekBackend.playbook("ai")
    assert "use_images = false" in DeepSeekBackend.playbook("ai")
    gemini = GeminiBackend.playbook("ai")
    assert "aistudio.google.com/apikey" in gemini and "rate_limit" in gemini
    assert OpenAIBackend.playbook("notification") == ""


# ------------------------------------------------------------- through aimm-configure


async def test_list_models_through_aimm_configure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    configure = pytest.importorskip("aimm_configure")
    monkeypatch.setenv("MY_DEEPSEEK", KEY)
    path = tmp_path / "config.toml"
    path.write_text(
        '[ai.openai]\nmodel = "gpt-4o"\n'
        '[ai.cheap]\nprovider = "deepseek"\napi_key = "${MY_DEEPSEEK}"\n'
    )
    tools = configure.ConfigTools(path)
    assert {"openai.list_models", "deepseek.list_models", "gemini.list_models"} <= set(
        tools.plugin_tools
    )
    result = await tools.call("deepseek.list_models", {"match": "gpt-4o"})
    assert result["tool"] == "deepseek.list_models"
    assert result["models"] == ["gpt-4o", "gpt-4o-mini"]
    # the section's ${MY_DEEPSEEK} was read
    assert clients[0].kwargs["api_key"] == KEY
    # without a key, the AI is told where to set one
    missing = await tools.call("openai.list_models", {})
    assert "OPENAI_API_KEY" in missing["error"]
    guide = tools.guide("ai")
    assert "gemini.list_models" in guide["tools"]
    for heading in ("## OpenAI", "## DeepSeek", "## Google Gemini"):
        assert heading in guide["playbook"]
