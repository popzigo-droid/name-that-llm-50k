"""NameThatLLM FingerprintKit: stylometric attribution & leak-free CV toolkit."""

from __future__ import annotations

__version__ = "1.0.0"

OFFICIAL_MODEL_CLASSES: tuple[str, ...] = (
    # OpenAI (5)
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    # Google (4)
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    # Anthropic (5)
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    # Qwen (1)
    "qwen3.8-max",
    # Z.ai (2)
    "glm-5.3",
    "glm-5.3-flash",
    # Moonshot AI (1)
    "kimi-k3",
)

MODEL_FAMILIES: dict[str, str] = {
    "gpt-5.5": "openai",
    "gpt-5.6-luna": "openai",
    "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai",
    "gpt-6-astra": "openai",
    "gemini-3.1-pro-preview": "google",
    "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google",
    "gemini-3.8-flash": "google",
    "claude-fable-5": "anthropic",
    "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic",
    "claude-opus-5": "anthropic",
    "claude-sonnet-5": "anthropic",
    "qwen3.8-max": "qwen",
    "glm-5.3": "zai",
    "glm-5.3-flash": "zai",
    "kimi-k3": "moonshot",
}

__all__ = [
    "__version__",
    "OFFICIAL_MODEL_CLASSES",
    "MODEL_FAMILIES",
]
