"""OpenAI, and the OpenAI-compatible services DeepSeek, Google Gemini and Ollama.

Each service is a provider of its own, so ``[ai.openai]``, ``[ai.deepseek]``, ``[ai.gemini]``
and ``[ai.ollama]`` work by name. A section with ``provider = "openai"`` and a ``base_url``
reaches any other server that speaks OpenAI's chat completions API.

The ``openai`` package is imported when a section first connects, not when aimm starts.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Type

from ai_marketplace_monitor.ai import AIBackend, AIConfig, ListingImage
from ai_marketplace_monitor.utils import hilight

if TYPE_CHECKING:
    from openai import OpenAI

PROJECT_URL = "https://github.com/BoPeng/ai-marketplace-monitor"
# seconds a request may take when the section sets no timeout
DEFAULT_TIMEOUT = 120
# how closely the model looks at the listing's photo
IMAGE_DETAILS = ("low", "high", "original", "auto")
# the key sent to a server that needs none (the openai package requires one)
NO_KEY = "unused"


def redact(text: str, secret: str | None) -> str:
    """``text`` without ``secret``."""
    return text.replace(secret, "<redacted>") if secret else text


class RequestError(RuntimeError):
    """A request the service did not answer.

    It keeps the ``status_code`` and ``response`` of the error it replaces, so that aimm waits
    as long as a rate-limited (429) request asks. Its message never includes the key.
    """

    def __init__(
        self: "RequestError", message: str, status_code: int | None = None, response: Any = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


def request_error(service: str, error: Exception, api_key: str | None) -> RequestError:
    """A ``RequestError`` for an error of the openai package, without the key."""
    status = getattr(error, "status_code", None)
    detail = redact(str(error), api_key)[:300] or type(error).__name__
    what = f"returned {status}" if status is not None else f"failed ({type(error).__name__})"
    return RequestError(f"{service} {what}: {detail}", status, getattr(error, "response", None))


@dataclass
class OpenAIConfig(AIConfig):
    """An ``[ai.*]`` section of OpenAI: its key is OPENAI_API_KEY unless it sets api_key."""

    api_key_env: ClassVar[str | None] = "OPENAI_API_KEY"
    requires_api_key: ClassVar[bool] = True

    # how closely the model looks at the listing's photo (OpenAI's image detail)
    image_detail: str = "low"

    def handle_api_key(self: "OpenAIConfig") -> None:
        # the key in the environment is for the service itself: a section that sends its
        # requests elsewhere (base_url) sets its own key, if its server needs one
        if self.base_url is not None and self.api_key is None:
            return
        super().handle_api_key()

    def handle_image_detail(self: "OpenAIConfig") -> None:
        if self.image_detail not in IMAGE_DETAILS:
            raise ValueError(
                f"AI service {hilight(self.name)} image_detail must be low, high, original, "
                "or auto."
            )


@dataclass
class DeepSeekConfig(OpenAIConfig):
    """An ``[ai.*]`` section of DeepSeek: its key is DEEPSEEK_API_KEY unless it sets api_key."""

    api_key_env: ClassVar[str | None] = "DEEPSEEK_API_KEY"


@dataclass
class GeminiConfig(OpenAIConfig):
    """An ``[ai.*]`` section of Gemini: its key is GEMINI_API_KEY unless it sets api_key."""

    api_key_env: ClassVar[str | None] = "GEMINI_API_KEY"


@dataclass
class OllamaConfig(OpenAIConfig):
    """An ``[ai.*]`` section of Ollama: no key, and a model the user has pulled."""

    api_key_env: ClassVar[str | None] = None
    requires_api_key: ClassVar[bool] = False

    def handle_model(self: "OllamaConfig") -> None:
        if not self.model and self.enabled is not False:
            raise ValueError(
                f"AI service {hilight(self.name)} requires a model you have pulled into "
                'Ollama, e.g. model = "gemma3".'
            )


class OpenAIBackend(AIBackend):
    """OpenAI's chat completions API, or that of any OpenAI-compatible server."""

    display_name = "OpenAI"
    type_description = "OpenAI's GPT models, or any OpenAI-compatible server (set base_url)"
    config_class: ClassVar[Type[AIConfig]] = OpenAIConfig
    default_model: ClassVar[str | None] = "gpt-4o"
    # the provider's name, as registered
    provider: ClassVar[str] = "openai"
    # where requests go unless the section sets base_url (None: OpenAI's own API)
    default_base_url: ClassVar[str | None] = None
    config: OpenAIConfig
    client: "OpenAI | None"

    @classmethod
    def starter_config(cls: Type["OpenAIBackend"], provider: str = "") -> str:
        lines = [f"[ai.{provider or cls.provider}]"]
        api_key_env = cls.config_class.api_key_env
        if api_key_env:
            lines.append(f'# api_key = "${{{api_key_env}}}"')
        lines.append(f'model = "{cls.default_model}"')
        return "\n".join(lines) + "\n"

    @classmethod
    def option_help(cls: Type["OpenAIBackend"]) -> Mapping[str, Any]:
        api_key_env = cls.config_class.api_key_env
        return {
            "model": f"The {cls.display_name} model to use; {cls.default_model} by default.",
            "api_key": (
                f"The {cls.display_name} API key; by default the environment variable "
                f"{api_key_env}, unless the section sets base_url."
            ),
            "base_url": (
                "The address of another OpenAI-compatible server, e.g. "
                '"http://localhost:8000/v1"; set api_key too if it needs one.'
            ),
            "image_detail": (
                "How closely the model looks at the listing's photo: low (the default, "
                "cheapest), high, original or auto."
            ),
        }

    @property
    def base_url(self: "OpenAIBackend") -> str | None:
        """Where requests go: the section's base_url, else the service's."""
        return self.config.base_url or self.default_base_url

    def connect(self: "OpenAIBackend") -> None:
        if self.client is None:
            from openai import OpenAI

            # no retries in the client: aimm retries, and spaces requests by rate_limit
            self.client = OpenAI(
                api_key=self.config.api_key or NO_KEY,
                base_url=self.base_url,
                timeout=DEFAULT_TIMEOUT,
                max_retries=0,
                default_headers={"X-Title": "AI Marketplace Monitor", "HTTP-Referer": PROJECT_URL},
            )
            if self.logger:
                self.logger.info(f"""{hilight("[AI]", "name")} {self.config.name} connected.""")

    def complete(
        self: "OpenAIBackend",
        system: str,
        prompt: str,
        image: ListingImage | None = None,
        timeout: float | None = None,
    ) -> str:
        assert self.client is not None
        content: Any = prompt
        if image is not None:
            content = [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": image.data_url, "detail": self.config.image_detail},
                },
            ]
        try:
            response: Any = self.client.chat.completions.create(
                model=self.model or "",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                stream=False,
                timeout=timeout or DEFAULT_TIMEOUT,
            )
        except Exception as e:
            # the error of the openai package may quote the key; this one never does
            raise request_error(self.display_name, e, self.config.api_key) from None
        usage = getattr(response, "usage", None)
        sent = getattr(usage, "prompt_tokens", None)
        received = getattr(usage, "completion_tokens", None)
        if isinstance(sent, int) and isinstance(received, int):
            self.last_usage = (sent, received)
        if not response.choices:
            raise RuntimeError(f"{self.display_name} returned no answer")
        return response.choices[0].message.content or ""


class DeepSeekBackend(OpenAIBackend):
    """DeepSeek, through its OpenAI-compatible API."""

    display_name = "DeepSeek"
    type_description = "DeepSeek's chat models"
    config_class = DeepSeekConfig
    default_model = "deepseek-chat"
    provider = "deepseek"
    default_base_url = "https://api.deepseek.com"


class GeminiBackend(OpenAIBackend):
    """Google Gemini, through its OpenAI-compatible endpoint."""

    display_name = "Google Gemini"
    type_description = "Google's Gemini models"
    config_class = GeminiConfig
    default_model = "gemini-2.5-flash"
    provider = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"


class OllamaBackend(OpenAIBackend):
    """Ollama, a server of local models, through its OpenAI-compatible API."""

    display_name = "Ollama"
    type_description = "models running on your own computer with Ollama (no API key)"
    config_class = OllamaConfig
    # Ollama serves the models the user has pulled: the section names one
    default_model = None
    provider = "ollama"
    default_base_url = "http://localhost:11434/v1"

    @classmethod
    def starter_config(cls: Type["OllamaBackend"], provider: str = "") -> str:
        return (
            f"[ai.{provider or cls.provider}]\n"
            '# a model you have pulled with "ollama pull"\n'
            'model = "gemma3"\n'
            f'# base_url = "{cls.default_base_url}"\n'
        )

    @classmethod
    def option_help(cls: Type["OllamaBackend"]) -> Mapping[str, Any]:
        return {
            **super().option_help(),
            "model": 'A model you have pulled with "ollama pull", e.g. gemma3 (required).',
            "api_key": "Not needed: Ollama has no keys.",
            "base_url": f"The address of the Ollama server; {cls.default_base_url} by default.",
        }
