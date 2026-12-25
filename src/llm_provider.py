"""Configurable LLM provider module supporting Google Gemini and OpenAI."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.config import get_settings
from src.utils import get_logger

logger = get_logger(__name__)


class LLMProviderError(Exception):
    """Base error for LLM provider failures."""


class LLMConfigError(LLMProviderError):
    """Raised when an API key or model configuration is missing/invalid."""


class LLMAuthError(LLMProviderError):
    """Raised when the provider rejects credentials (401/403/invalid key)."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the provider rate limit or quota is exceeded (429)."""


class LLMNetworkError(LLMProviderError):
    """Raised on network timeouts or connection errors."""


@dataclass
class LLMResponse:
    """Structured response returned by an LLM provider."""

    text: str
    provider: str
    model: str
    latency_ms: float


def _is_placeholder_key(key: str | None) -> bool:
    if not key:
        return True
    cleaned = key.strip()
    return not cleaned or cleaned.startswith("your_") or cleaned == "REPLACE_ME"


def _classify_exception(exc: Exception, provider: str) -> LLMProviderError:
    """Map SDK exceptions into clear, user-actionable domain errors."""
    msg = str(exc)
    low = msg.lower()

    if any(
        token in low
        for token in (
            "api_key_invalid",
            "invalid api key",
            "api key not valid",
            "incorrect api key",
            "unauthorized",
            "401",
            "403",
            "permission denied",
            "authentication",
        )
    ):
        return LLMAuthError(
            f"{provider} rejected the API key. Double-check your key in .env or Settings and try again."
        )

    if any(
        token in low
        for token in (
            "rate limit",
            "resource_exhausted",
            "quota",
            "429",
            "too many requests",
        )
    ):
        return LLMRateLimitError(
            f"{provider} rate limit or quota exceeded. Please wait briefly or switch models."
        )

    if any(
        token in low
        for token in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "timeout",
            "timed out",
            "deadline",
            "504",
            "connection",
            "network",
            "dns",
            "socket",
            "unreachable",
            "name or service not known",
        )
    ):
        return LLMNetworkError(
            f"{provider} is temporarily unavailable or timed out. Please retry in a few seconds or switch models."
        )

    if "not found" in low and "model" in low:
        return LLMConfigError(
            f"The selected {provider} model was not found or is unavailable for your key. "
            f"Try choosing another model in Settings. Details: {msg[:180]}"
        )

    return LLMProviderError(f"{provider} request failed: {msg[:240]}")


class BaseLLMProvider(ABC):
    """Abstract interface for grounded LLM generation."""

    provider_name: str = "base"

    def __init__(self, api_key: str, model: str, timeout_seconds: int = 45) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    @abstractmethod
    def generate(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Generate text from separated system instructions and user prompt."""


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider using the official google-genai SDK."""

    provider_name = "Google Gemini"

    def __init__(self, api_key: str, model: str | None = None, timeout_seconds: int = 45) -> None:
        settings = get_settings()
        super().__init__(
            api_key=api_key,
            model=(model or settings.gemini_model).strip(),
            timeout_seconds=timeout_seconds,
        )
        if _is_placeholder_key(self.api_key):
            raise LLMConfigError(
                "GEMINI_API_KEY is not configured. Add it to your .env file "
                "(see .env.example) or enter it temporarily in Dataset Management."
            )

    def generate(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.timeout_seconds * 1000),
            )
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=1536,
            )
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise LLMProviderError(
                    "Gemini returned an empty response. Try rephrasing your question."
                )
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.error("Gemini API error: %s", exc.__class__.__name__)
            raise _classify_exception(exc, self.provider_name) from exc

        elapsed = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            latency_ms=round(elapsed, 1),
        )


class OpenAIProvider(BaseLLMProvider):
    """Optional OpenAI API provider using the official openai SDK."""

    provider_name = "OpenAI"

    def __init__(self, api_key: str, model: str | None = None, timeout_seconds: int = 45) -> None:
        settings = get_settings()
        super().__init__(
            api_key=api_key,
            model=(model or settings.openai_model).strip(),
            timeout_seconds=timeout_seconds,
        )
        if _is_placeholder_key(self.api_key):
            raise LLMConfigError(
                "OPENAI_API_KEY is not configured. Add it to your .env file "
                "or switch the provider to Google Gemini."
            )

    def generate(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key, timeout=float(self.timeout_seconds))
            completion = client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=1536,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                raise LLMProviderError(
                    "OpenAI returned an empty response. Try rephrasing your question."
                )
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.error("OpenAI API error: %s", exc.__class__.__name__)
            raise _classify_exception(exc, self.provider_name) from exc

        elapsed = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            latency_ms=round(elapsed, 1),
        )


def get_llm_status(provider: str | None = None) -> tuple[bool, str, str]:
    """Return (is_configured, provider_label, model_name) without exposing keys."""
    settings = get_settings()
    chosen = (provider or settings.llm_provider or "gemini").strip().lower()
    if chosen == "openai":
        ok = not _is_placeholder_key(settings.openai_api_key)
        return ok, "OpenAI", settings.openai_model
    ok = not _is_placeholder_key(settings.gemini_api_key)
    return ok, "Google Gemini", settings.gemini_model


def get_llm_provider(
    provider: str | None = None,
    model: str | None = None,
    api_key_override: str | None = None,
    timeout_seconds: int | None = None,
) -> BaseLLMProvider:
    """Instantiate the configured LLM provider safely."""
    settings = get_settings()
    chosen = (provider or settings.llm_provider or "gemini").strip().lower()
    timeout = timeout_seconds or settings.llm_timeout_seconds

    if chosen == "openai":
        key = (api_key_override or settings.openai_api_key).strip()
        return OpenAIProvider(api_key=key, model=model or settings.openai_model, timeout_seconds=timeout)
    if chosen == "gemini":
        key = (api_key_override or settings.gemini_api_key).strip()
        return GeminiProvider(api_key=key, model=model or settings.gemini_model, timeout_seconds=timeout)

    raise LLMConfigError(
        f"Unsupported LLM provider '{chosen}'. Supported providers are 'gemini' and 'openai'."
    )
