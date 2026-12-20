"""Black-box LLM backend abstraction with truncation-consistent retry (4096 -> 16384)."""

from __future__ import annotations

import hashlib
import os
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from evodrl.core.config import LLMBackendConfig


@dataclass
class LLMResponse:
    """Output from a frozen black-box LLM call (text only — no token logits)."""

    text: str
    finish_reason: str = "stop"
    retried_extended: bool = False
    usage: dict[str, int] | None = None


class LLMBackend(ABC):
    """Abstract black-box LLM interface supporting truncation-consistent retry."""

    def __init__(self, config: LLMBackendConfig) -> None:
        self.config = config

    @abstractmethod
    def _complete_once(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Execute a single chat completion call."""

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_truncation_retry: bool = True,
    ) -> LLMResponse:
        """Complete messages with the paper's truncation-consistent retry protocol.

        First calls with `initial_max_tokens` (default 4096). If the rollout truncates
        (`finish_reason == 'length'`), performs a single retry at `retry_max_tokens` (16384).
        """
        temp = self.config.eval_temperature if temperature is None else temperature
        tok_limit = self.config.initial_max_tokens if max_tokens is None else max_tokens
        resp = self._complete_once(messages, temperature=temp, max_tokens=tok_limit)

        if (
            enable_truncation_retry
            and resp.finish_reason == "length"
            and self.config.retry_max_tokens > tok_limit
        ):
            retry_resp = self._complete_once(
                messages,
                temperature=temp,
                max_tokens=self.config.retry_max_tokens,
            )
            retry_resp.retried_extended = True
            return retry_resp

        return resp


class OpenAICompatibleBackend(LLMBackend):
    """Works with OpenAI, DeepSeek, vLLM, OpenRouter, Together, Ollama, etc."""

    def __init__(self, config: LLMBackendConfig) -> None:
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAICompatibleBackend. "
                "Install with: pip install 'distilling-sparse-data-slm[openai]'"
            ) from exc

        api_key = os.environ.get(config.api_key_env, "")
        kwargs: dict[str, Any] = {"api_key": api_key or "EMPTY", "timeout": config.timeout_seconds}
        if config.api_base:
            kwargs["base_url"] = config.api_base
        self._client = OpenAI(**kwargs)

    def _complete_once(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        completion = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = completion.choices[0]
        text = choice.message.content or ""
        finish_reason = choice.finish_reason or "stop"
        usage = None
        if completion.usage is not None:
            usage = {
                "prompt_tokens": int(completion.usage.prompt_tokens or 0),
                "completion_tokens": int(completion.usage.completion_tokens or 0),
            }
        return LLMResponse(text=text, finish_reason=finish_reason, usage=usage)


class GeminiBackend(LLMBackend):
    """Google Gemini API backend using the official google-genai SDK."""

    def __init__(self, config: LLMBackendConfig) -> None:
        super().__init__(config)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai package is required for GeminiBackend. "
                "Install with: pip install 'distilling-sparse-data-slm[gemini]'"
            ) from exc

        api_key = os.environ.get(config.api_key_env) or os.environ.get("GEMINI_API_KEY")
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def _complete_once(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        user_parts = [m["content"] for m in messages if m["role"] != "system"]
        prompt = "\n\n".join(user_parts)
        cfg = self._types.GenerateContentConfig(
            system_instruction="\n".join(system_parts) if system_parts else None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        response = self._client.models.generate_content(
            model=self.config.model,
            contents=prompt,
            config=cfg,
        )
        text = response.text or ""
        finish_reason = "stop"
        if response.candidates:
            fr = str(getattr(response.candidates[0], "finish_reason", "STOP")).upper()
            if "MAX_TOKENS" in fr:
                finish_reason = "length"
        return LLMResponse(text=text, finish_reason=finish_reason)


class MockLLMBackend(LLMBackend):
    """Deterministic/stochastic mock black-box LLM for tests and local dry runs.

    Supports both:
      - Answering C-way decision prompts (with program-dependent specialization so
        evolved teachers exhibit realistic cross-context complementarity & Oracle headroom).
      - Generating mutated decision programs when prompted by the Stage 1 evolver.
    """

    def __init__(
        self,
        config: LLMBackendConfig | None = None,
        seed: int = 0,
        simulate_truncation_rate: float = 0.0,
    ) -> None:
        super().__init__(config or LLMBackendConfig(provider="mock", model="mock-teacher"))
        self.seed = seed
        self.simulate_truncation_rate = simulate_truncation_rate
        self._call_count = 0

    def _complete_once(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        self._call_count += 1
        joined = "\n".join(m["content"] for m in messages)

        # Detect Stage 1 meta-evolution prompt
        if "EVODRL_MUTATE_PROGRAM" in joined:
            idx = self._call_count
            payload = (
                "```json\n"
                "{\n"
                f'  "system_prompt": "You are a specialized decision analyst (variant {idx}). '
                'Carefully match context cues against each candidate option.",\n'
                f'  "context_template": "Domain={{domain}} | Evidence: {{context}}",\n'
                f'  "example_selection_rule": "{["none", "domain_matched", "tfidf_similar", "random"][idx % 4]}",\n'
                f'  "pre_answer_guidance": "Weigh signal #{idx % 5 + 1} carefully, then output ONLY the single choice label."\n'
                "}\n"
                "```"
            )
            return LLMResponse(text=payload, finish_reason="stop")

        # Simulate occasional truncation on initial max_tokens
        h = int(hashlib.sha256(f"{self.seed}:{joined}".encode()).hexdigest()[:8], 16)
        rng = random.Random(h)
        if (
            self.simulate_truncation_rate > 0.0
            and max_tokens <= self.config.initial_max_tokens
            and rng.random() < self.simulate_truncation_rate
        ):
            return LLMResponse(text="Let me think step by step about...", finish_reason="length")

        # Extract candidate lines to score lexical overlap with context + program specialization
        user_msg = messages[-1]["content"]
        sys_msg = messages[0]["content"] if messages[0]["role"] == "system" else ""
        cand_matches = re.findall(r"^([1-9A-Z])\.\s+(.+)$", user_msg, flags=re.MULTILINE)
        if not cand_matches:
            return LLMResponse(text="1", finish_reason="stop")

        context_words = set(re.findall(r"[a-zA-Z0-9_]+", user_msg.lower()))
        sys_hash = int(hashlib.sha256(sys_msg.encode()).hexdigest()[:8], 16)

        best_label = cand_matches[0][0]
        best_score = -1e9
        for lbl, cand_text in cand_matches:
            c_words = set(re.findall(r"[a-zA-Z0-9_]+", cand_text.lower()))
            overlap = len(context_words & c_words)
            # Program-specific deterministic perturbation creates realistic teacher diversity
            prog_bias = ((sys_hash ^ int(hashlib.sha256(cand_text.encode()).hexdigest()[:8], 16)) % 100) / 100.0
            score = overlap * 1.5 + prog_bias * 2.0
            if score > best_score:
                best_score = score
                best_label = lbl

        return LLMResponse(text=best_label, finish_reason="stop")


def build_llm_backend(config: LLMBackendConfig) -> LLMBackend:
    """Factory for Stage 1 black-box LLM backends."""
    if config.provider == "openai_compatible":
        return OpenAICompatibleBackend(config)
    if config.provider == "gemini":
        return GeminiBackend(config)
    if config.provider == "mock":
        return MockLLMBackend(config)
    raise ValueError(f"Unknown LLM backend provider: {config.provider}")
