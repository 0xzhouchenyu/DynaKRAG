"""OpenAI-compatible LLM client with deterministic decoding and token accounting."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    """Text completion and token usage returned by a single LLM call."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    """Minimal protocol required by DynaKRAG for control, compression, and answer calls."""

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> LLMResponse:
        ...


class OpenAICompatibleLLM:
    """HTTP client for vLLM or any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    Supports local vLLM servers (e.g., Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct)
    as well as hosted endpoints (e.g., GPT-4o-mini). Uses deterministic decoding
    (``temperature=0.0``) by default and records prompt/completion token usage.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "qwen2.5-7b-instruct",
        api_key: str | None = None,
        timeout: int = 120,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "max_tokens": int(max_new_tokens),
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
                choices = data.get("choices") or []
                content = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    content = str(msg.get("content") or choices[0].get("text") or "")
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=content.strip(),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"LLM completion failed after {self.max_retries} attempts: {last_err}")
