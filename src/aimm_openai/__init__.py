"""OpenAI and OpenAI-compatible AI services (DeepSeek, Gemini, Ollama) for AI Marketplace Monitor."""

from .ai import (
    DeepSeekBackend,
    DeepSeekConfig,
    GeminiBackend,
    GeminiConfig,
    OllamaBackend,
    OllamaConfig,
    OpenAIBackend,
    OpenAIConfig,
    RequestError,
)

__version__ = "0.1.0"

__all__ = [
    "DeepSeekBackend",
    "DeepSeekConfig",
    "GeminiBackend",
    "GeminiConfig",
    "OllamaBackend",
    "OllamaConfig",
    "OpenAIBackend",
    "OpenAIConfig",
    "RequestError",
]
