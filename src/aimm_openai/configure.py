"""What the OpenAI services add to aimm's configure chat: a list_models tool, and playbooks.

The tools are plain data (see ``OpenAIBackend.configure_tools``): aimm-configure is not
imported. ``list_models`` finds model names that the chat then sets; it changes nothing.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Type

if TYPE_CHECKING:
    from .ai import OpenAIBackend

# seconds the service may take to list its models
TOOL_TIMEOUT = 20
# the most models a listing returns (OpenAI has well over a hundred)
MAX_MODELS = 150

PLAYBOOKS: Dict[str, str] = {
    "openai": """\
- Get a key at https://platform.openai.com/api-keys. Keep it out of the file: the user sets
  the environment variable OPENAI_API_KEY, which the section reads by default (or
  `api_key = "${OPENAI_API_KEY}"`).
- The default model is gpt-4o. openai.list_models lists the models the key may use; a
  smaller one (e.g. gpt-4o-mini) costs less. Pick one that reads images: aimm sends the
  listing's photo. `use_images = 3` sends up to three photos, at the cost of their tokens.
- Any other OpenAI-compatible server (vLLM, LM Studio, OpenRouter...): a section with
  `provider = "openai"` and its `base_url`, and its own `api_key` if it needs one (the
  OPENAI_API_KEY is never sent elsewhere). openai.list_models asks that server too.
- For models the user runs with Ollama, aimm-ollama is the plugin: no OpenAI account.""",
    "deepseek": """\
- Get a key at https://platform.deepseek.com/api_keys; the user sets the environment
  variable DEEPSEEK_API_KEY, which the section reads by default.
- The default model is deepseek-chat; deepseek.list_models lists the others.
- DeepSeek's models may not read images: if ratings fail with the photo, set
  `use_images = false` (aimm otherwise retries each listing without it).""",
    "gemini": """\
- Get a key at https://aistudio.google.com/apikey; the user sets the environment variable
  GEMINI_API_KEY, which the section reads by default.
- The default model is gemini-2.5-flash, which reads images; gemini.list_models lists the
  models the key may use.
- A free key is limited in requests per minute and per day: set `rate_limit` to its limit
  (e.g. "10/minute") so aimm spaces its requests.""",
}


def section_key(cls: Type["OpenAIBackend"], section: Mapping[str, Any]) -> str | None:
    """The key a section sends: its own, else the service's variable (not to another server)."""
    key = section.get("api_key")
    if isinstance(key, str) and key.strip():
        return key.strip()
    env = cls.config_class.api_key_env
    if section.get("base_url") or not env:
        return None
    return os.environ.get(env) or None


def model_name(model_id: str) -> str:
    """A model's name as a section sets it (Gemini lists ``models/gemini-...``)."""
    return model_id[len("models/") :] if model_id.startswith("models/") else model_id


def lister(cls: Type["OpenAIBackend"]) -> Callable[..., Dict[str, Any]]:
    """The list_models tool of the service ``cls``."""
    from .ai import NO_KEY, request_error

    def list_models(section: Mapping[str, Any], match: str = "") -> Dict[str, Any]:
        from openai import OpenAI

        key = section_key(cls, section)
        base_url = section.get("base_url") or cls.default_base_url
        if key is None and not section.get("base_url"):
            env = cls.config_class.api_key_env
            raise ValueError(
                f"{cls.display_name} needs a key to list its models: set the environment "
                f"variable {env}, or the section's api_key."
            )
        client = OpenAI(
            api_key=key or NO_KEY, base_url=base_url, timeout=TOOL_TIMEOUT, max_retries=0
        )
        try:
            models = [model_name(m.id) for m in client.models.list()]
        except Exception as e:
            # the error of the openai package may quote the key; this one never does
            raise request_error(cls.display_name, e, key) from None
        found = sorted({m for m in models if match.lower() in m.lower()})
        result: Dict[str, Any] = {
            "service": cls.display_name,
            "models": found[:MAX_MODELS],
            "default_model": cls.default_model,
        }
        if base_url:
            result["base_url"] = base_url
        if len(found) > MAX_MODELS:
            result["more"] = f"{len(found) - MAX_MODELS} more; give match to narrow the list"
        return result

    return list_models


def configure_tools(cls: Type["OpenAIBackend"]) -> List[Dict[str, Any]]:
    """The tools of ``[ai.*]`` sections of the service ``cls``, as aimm-configure takes them."""
    return [
        {
            "name": "list_models",
            "help": (
                f"The models {cls.display_name} offers the section's key (or the server at "
                "its base_url), for the model option."
            ),
            "args": {"match": "(optional) part of a model name, e.g. mini"},
            "run": lister(cls),
        }
    ]
