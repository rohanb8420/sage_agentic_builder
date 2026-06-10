"""OpenAI API-compatible LLM wrapper with deterministic mock fallback."""

from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
from pydantic import BaseModel, Field

from agentic_lab.config import Settings


class ChatMessage(BaseModel):
    """Message sent to or returned from a chat model."""

    role: str
    content: str


class LLMResponse(BaseModel):
    """Normalized chat completion response."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_estimate_usd: float = 0.0


class LLMClient(Protocol):
    """Protocol implemented by LLM providers."""

    def complete(self, messages: list[ChatMessage], temperature: float = 0.0) -> LLMResponse:
        """Return a completion for the provided messages."""


class MockLLM:
    """Deterministic local model used when no API key is configured."""

    def complete(self, messages: list[ChatMessage], temperature: float = 0.0) -> LLMResponse:
        del temperature
        prompt = "\n".join(message.content for message in messages)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        lower_prompt = prompt.lower()
        if "critic" in lower_prompt or "review" in lower_prompt:
            content = "The answer is grounded in tool observations and is acceptable."
        elif "plan" in lower_prompt:
            content = "1. Identify needed tools. 2. Execute tools. 3. Synthesize final answer."
        else:
            content = f"Mock response {digest}: use available tool observations to answer."
        tokens = max(1, len(prompt.split()))
        return LLMResponse(
            content=content, prompt_tokens=tokens, completion_tokens=len(content.split())
        )


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat completions client.

    The wrapper intentionally depends on HTTP semantics rather than a provider SDK so it works with
    OpenAI, local gateways, and compatible inference servers.
    """

    def __init__(self, settings: Settings, timeout_s: float = 30.0) -> None:
        self.settings = settings
        self.timeout_s = timeout_s

    def complete(self, messages: list[ChatMessage], temperature: float = 0.0) -> LLMResponse:
        if not self.settings.openai_api_key:
            return MockLLM().complete(messages, temperature=temperature)

        payload = {
            "model": self.settings.openai_model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"

        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        usage = data.get("usage", {})
        content = data["choices"][0]["message"]["content"]
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        # Conservative estimate for examples; replace with provider pricing in production.
        cost = ((prompt_tokens * 0.15) + (completion_tokens * 0.60)) / 1_000_000
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_estimate_usd=cost,
        )


class PromptTemplate(BaseModel):
    """Simple serializable prompt template."""

    name: str
    template: str
    metadata: dict[str, str] = Field(default_factory=dict)

    def render(self, **values: object) -> str:
        """Render with Python format placeholders."""

        return self.template.format(**values)
