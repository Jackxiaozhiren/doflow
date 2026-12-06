"""Unified LLM adapter: local Ollama, BYOK providers, and pure-statistical offline.

No network access happens unless a provider is explicitly configured via
``DOFLOW_LLM_PROVIDER``. With the default ``none`` provider the entire causal
pipeline remains fully functional; only domain-prior extraction is skipped.
"""

from __future__ import annotations

import json
import os
from typing import Any, Final, Literal, cast

import httpx
from pydantic import BaseModel, Field

Provider = Literal["none", "ollama", "openai", "anthropic", "gemini"]

SUPPORTED_PROVIDERS: Final[tuple[Provider, ...]] = (
    "none",
    "ollama",
    "openai",
    "anthropic",
    "gemini",
)
DEFAULT_OLLAMA_HOST: Final[str] = "http://localhost:11434"

_ENDPOINTS: Final[dict[str, str]] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
}


class LLMError(RuntimeError):
    """Raised for unavailable providers, malformed payloads, or request failures."""


class LLMConfig(BaseModel):
    """Runtime configuration; ``api_key`` is deliberately excluded from reprs."""

    provider: Provider = "none"
    model: str = ""
    api_key: str = Field(default="", repr=False)
    host: str = DEFAULT_OLLAMA_HOST
    timeout_s: float = Field(default=30.0, gt=0)

    @classmethod
    def from_env(cls) -> LLMConfig:
        raw = os.getenv("DOFLOW_LLM_PROVIDER", "none").strip().lower()
        provider: Provider = "none"
        if raw in SUPPORTED_PROVIDERS:
            provider = raw
        elif raw == "offline":
            provider = "none"
        else:
            raise LLMError(
                f"DOFLOW_LLM_PROVIDER must be one of {', '.join(SUPPORTED_PROVIDERS)}; got {raw!r}"
            )
        timeout_raw = os.getenv("DOFLOW_LLM_TIMEOUT", "30")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise LLMError("DOFLOW_LLM_TIMEOUT must be a positive number") from exc
        return cls(
            provider=provider,
            model=os.getenv("DOFLOW_LLM_MODEL", ""),
            api_key=os.getenv("DOFLOW_API_KEY", ""),
            host=os.getenv("DOFLOW_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
            timeout_s=timeout,
        )

    @property
    def available(self) -> bool:
        """True only when a provider and a concrete model are both configured."""
        return self.provider != "none" and bool(self.model)


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a completion, tolerating markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise LLMError("LLM response does not contain a JSON object")
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM response is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise LLMError("LLM response JSON must be an object")
    return cast(dict[str, Any], parsed)


def parse_completion(provider: Provider, payload: dict[str, Any]) -> str:
    """Extract the text completion from a provider-specific JSON payload."""
    try:
        if provider == "ollama":
            return _as_text(payload["response"])
        if provider == "openai":
            choices = cast(list[dict[str, Any]], payload["choices"])
            return _as_text(choices[0]["message"]["content"])
        if provider == "anthropic":
            blocks = cast(list[dict[str, Any]], payload["content"])
            return _as_text(blocks[0]["text"])
        if provider == "gemini":
            candidates = cast(list[dict[str, Any]], payload["candidates"])
            parts = cast(list[dict[str, Any]], candidates[0]["content"]["parts"])
            return _as_text(parts[0]["text"])
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected {provider} response shape") from exc
    raise LLMError("no completion parser for the offline provider")


def _as_text(value: Any) -> str:
    if not isinstance(value, str):
        raise LLMError("completion text must be a string")
    return value


class LLMClient:
    """Thin synchronous adapter; structured validation lives in the caller."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config if config is not None else LLMConfig.from_env()

    @property
    def available(self) -> bool:
        return self.config.available

    def complete(self, prompt: str) -> str:
        """Send one prompt and return the raw text completion."""
        if not self.available:
            raise LLMError("LLM provider is not configured; offline mode does not call any model")
        url, body, headers = self._build_request(prompt)
        try:
            with httpx.Client(timeout=self.config.timeout_s) as client:
                response = client.post(url, json=body, headers=headers)
                response.raise_for_status()
                payload = cast(dict[str, Any], response.json())
        except httpx.HTTPError as exc:
            # Do not include the exception string: Gemini URLs carry the API key.
            raise LLMError(f"{self.config.provider} request failed ({type(exc).__name__})") from exc
        return parse_completion(self.config.provider, payload)

    def complete_json(self, prompt: str) -> dict[str, Any]:
        return extract_json(self.complete(prompt))

    def _build_request(self, prompt: str) -> tuple[str, dict[str, Any], dict[str, str]]:
        config = self.config
        if config.provider == "ollama":
            url = config.host.rstrip("/") + "/api/generate"
            body: dict[str, Any] = {
                "model": config.model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
            }
            return url, body, {}
        if config.provider == "openai":
            return (
                _ENDPOINTS["openai"],
                {
                    "model": config.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
                {"Authorization": f"Bearer {config.api_key}"},
            )
        if config.provider == "anthropic":
            return (
                _ENDPOINTS["anthropic"],
                {
                    "model": config.model,
                    "max_tokens": 2048,
                    "messages": [{"role": "user", "content": prompt}],
                },
                {"x-api-key": config.api_key, "anthropic-version": "2023-06-01"},
            )
        if config.provider == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{config.model}:generateContent?key={config.api_key}"
            )
            return url, {"contents": [{"parts": [{"text": prompt}]}]}, {}
        raise LLMError("no request builder for the offline provider")
