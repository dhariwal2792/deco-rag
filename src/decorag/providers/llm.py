"""Provider-agnostic LLM generation backends (local extractive, OpenAI, Gemini, Ollama)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from decorag.config import Settings


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


class BaseLLM(ABC):
    name: str

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResult:
        """Generate a completion given system and user prompts."""


class LocalExtractiveLLM(BaseLLM):
    """Deterministic zero-cost extractive responder for offline testing and reproducible CI.

    Synthesizes an answer directly from the highest-ranked retrieved context blocks
    provided in the user prompt.
    """

    def __init__(self) -> None:
        self.name = "local_extractive"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResult:
        marker = "CONTEXT:"
        if marker in user_prompt:
            ctx = user_prompt.split(marker, 1)[1].strip()
        else:
            ctx = user_prompt.strip()
        # Return top context excerpt (capped for readability)
        answer = ctx[:600].strip() if ctx else "No relevant context found."
        prompt_tokens = max(1, len((system_prompt + user_prompt).split()))
        completion_tokens = max(1, len(answer.split()))
        return LLMResult(
            text=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
        )


class OpenAILLM(BaseLLM):
    """OpenAI chat completion provider."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self.name = f"openai:{model}"
        self._model = model
        self._client = OpenAI(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResult:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        # Approximate gpt-4o-mini rates ($0.15/1M in, $0.60/1M out)
        cost = (p_tok * 0.15 + c_tok * 0.60) / 1_000_000.0
        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=cost,
        )


class AnthropicLLM(BaseLLM):
    """Anthropic Messages API provider using core `httpx` (no extra SDK required)."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6") -> None:
        self.name = f"anthropic:{model}"
        self._api_key = api_key
        self._model = model

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResult:
        del temperature  # Newer Claude models reject explicit temperature
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self._model,
                "max_tokens": 16000,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("input_tokens", 0) or 0)
        c_tok = int(usage.get("output_tokens", 0) or 0)
        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=0.0,
        )


class GeminiLLM(BaseLLM):
    """Google Gemini generation provider."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai
        from google.genai import types

        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResult:
        resp = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        text = resp.text or ""
        meta = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        cost = (p_tok * 0.15 + c_tok * 0.60) / 1_000_000.0
        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=cost,
        )


class OllamaLLM(BaseLLM):
    """Local Ollama REST generation provider."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1:8b") -> None:
        self.name = f"ollama:{model}"
        self._base_url = base_url.rstrip("/")
        self._model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResult:
        payload = {
            "model": self._model,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": max_tokens or 220, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt[:8000]},
            ],
        }
        resp = httpx.post(f"{self._base_url}/api/chat", json=payload, timeout=180.0)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        return LLMResult(
            text=text,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            estimated_cost_usd=0.0,
        )


def create_llm(settings: Settings) -> BaseLLM:
    provider = settings.decorag_llm_provider
    if provider == "local_extractive":
        return LocalExtractiveLLM()
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for openai LLM provider.")
        return OpenAILLM(api_key=settings.openai_api_key, model=settings.decorag_llm_model)
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for anthropic LLM provider.")
        return AnthropicLLM(api_key=settings.anthropic_api_key, model=settings.decorag_llm_model)
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini LLM provider.")
        return GeminiLLM(api_key=settings.gemini_api_key, model=settings.decorag_llm_model)
    if provider == "ollama":
        return OllamaLLM(base_url=settings.ollama_base_url, model=settings.decorag_llm_model)
    raise ValueError(f"Unsupported LLM provider: {provider}")
