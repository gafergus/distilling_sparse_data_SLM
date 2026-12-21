"""Built-in presets for FREE big teacher LLMs so anyone can test EvoDRL at zero cost.

Each preset configures the right provider, OpenAI-compatible base URL (if applicable),
default large model name, and expected API key environment variable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelPreset:
    name: str
    provider: Literal["openai_compatible", "gemini", "mock"]
    model: str
    api_base: str | None
    api_key_env: str
    description: str
    signup_url: str
    rate_limit_note: str


FREE_MODEL_PRESETS: dict[str, ModelPreset] = {
    "gemini_flash_free": ModelPreset(
        name="gemini_flash_free",
        provider="gemini",
        model="gemini-2.5-flash",
        api_base=None,
        api_key_env="GEMINI_API_KEY",
        description="Google Gemini 2.5 Flash via Google AI Studio free tier (fast, high quality).",
        signup_url="https://aistudio.google.com/apikey",
        rate_limit_note="Free tier available without a credit card; keep max_concurrency <= 4.",
    ),
    "groq_llama70b": ModelPreset(
        name="groq_llama70b",
        provider="openai_compatible",
        model="llama-3.3-70b-versatile",
        api_base="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        description="Meta Llama 3.3 70B on Groq free tier (ultra-fast OpenAI-compatible API).",
        signup_url="https://console.groq.com/keys",
        rate_limit_note="Free tier has per-minute token/request caps; keep max_concurrency <= 4.",
    ),
    "openrouter_free": ModelPreset(
        name="openrouter_free",
        provider="openai_compatible",
        model="meta-llama/llama-3.3-70b-instruct:free",
        api_base="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        description="OpenRouter free big models (e.g. Llama 3.3 70B :free, DeepSeek R1 :free).",
        signup_url="https://openrouter.ai/keys",
        rate_limit_note="Free :free routes have daily/minute caps; keep max_concurrency <= 2.",
    ),
    "openrouter_deepseek_free": ModelPreset(
        name="openrouter_deepseek_free",
        provider="openai_compatible",
        model="deepseek/deepseek-r1:free",
        api_base="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        description="DeepSeek R1 reasoning model via OpenRouter free tier.",
        signup_url="https://openrouter.ai/keys",
        rate_limit_note="Free route; reasoning tokens may trigger 4096->16384 retry automatically.",
    ),
    "github_models_free": ModelPreset(
        name="github_models_free",
        provider="openai_compatible",
        model="gpt-4o-mini",
        api_base="https://models.inference.ai.azure.com",
        api_key_env="GITHUB_TOKEN",
        description="GitHub Models free prototyping tier using your GitHub Personal Access Token.",
        signup_url="https://github.com/marketplace/models",
        rate_limit_note="Free prototyping quota tied to GitHub account; keep max_concurrency <= 2.",
    ),
    "ollama_local": ModelPreset(
        name="ollama_local",
        provider="openai_compatible",
        model="qwen2.5:14b",
        api_base="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        description="100% free, unlimited local big teacher running via Ollama on your own machine.",
        signup_url="https://ollama.com/download",
        rate_limit_note="No API key needed (run `ollama pull qwen2.5:14b` first); max_concurrency=1-2.",
    ),
    "mock": ModelPreset(
        name="mock",
        provider="mock",
        model="mock-teacher",
        api_base=None,
        api_key_env="",
        description="Offline deterministic mock teacher for instant zero-cost tests & CI.",
        signup_url="N/A (runs offline)",
        rate_limit_note="Instant, no network or API key required.",
    ),
}


def get_preset(name: str) -> ModelPreset:
    if name not in FREE_MODEL_PRESETS:
        available = ", ".join(sorted(FREE_MODEL_PRESETS))
        raise ValueError(f"Unknown model preset '{name}'. Available presets: {available}")
    return FREE_MODEL_PRESETS[name]


def format_presets_table() -> str:
    """Return a clean, readable summary of all built-in free model presets."""
    lines = ["Available Free Big-Model Presets for Stage 1 Teacher:", ""]
    for p in FREE_MODEL_PRESETS.values():
        env_info = p.api_key_env if p.api_key_env else "(none needed)"
        lines.append(f"  * {p.name}")
        lines.append(f"      Model:      {p.model}  (provider={p.provider})")
        if p.api_base:
            lines.append(f"      API Base:   {p.api_base}")
        lines.append(f"      Env Var:    {env_info}")
        lines.append(f"      Signup:     {p.signup_url}")
        lines.append(f"      Notes:      {p.description} {p.rate_limit_note}")
    return "\n".join(lines)
