"""OpenAI and OpenAI-compatible AI services (DeepSeek, Gemini) for AI Marketplace Monitor."""

from .ai import (
    DeepSeekBackend,
    DeepSeekConfig,
    GeminiBackend,
    GeminiConfig,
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
    "OpenAIBackend",
    "OpenAIConfig",
    "RequestError",
]
