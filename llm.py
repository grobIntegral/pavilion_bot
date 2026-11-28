"""Клиенты языковых моделей с потоковым ответом: DeepSeek и Gemma (Google AI Studio)."""

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

log = logging.getLogger(__name__)

RETRY_CODES = (429, 500, 502, 503)


class LLMError(Exception):
    pass


class BaseClient:
    name = "base"

    def __init__(self, api_key: str, model: str, system_prompt: str):
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15))

    async def stream(self, prompt: str, history: list[dict] | None = None) -> AsyncIterator[str]:
        raise NotImplementedError
        yield ""

    async def complete(self, prompt: str) -> str:
        """Полный ответ одной строкой (без потоковой печати)."""
        return "".join([p async for p in self.stream(prompt)]).strip()

    async def close(self):
        await self._http.aclose()


class DeepSeekClient(BaseClient):
    """OpenAI-совместимый API DeepSeek. Модель deepseek-chat — быстрая, без «размышлений»."""

    name = "DeepSeek"
    URL = "https://api.deepseek.com/chat/completions"

    async def stream(self, prompt, history=None):
        messages = [{"role": "system", "content": self.system_prompt}]
        for h in history or []:
            messages.append({"role": "assistant" if h["role"] == "model" else "user", "content": h["text"]})
        messages.append({"role": "user", "content": prompt})
        body = {"model": self.model, "messages": messages, "stream": True, "temperature": 1.0, "max_tokens": 2500}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        for attempt in range(3):
            async with self._http.stream("POST", self.URL, json=body, headers=headers) as resp:
                if resp.status_code in RETRY_CODES and attempt < 2:
                    log.warning("DeepSeek %s, повтор", resp.status_code)
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    raise LLMError(f"DeepSeek HTTP {resp.status_code}: {(await resp.aread())[:300]!r}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                return


class GemmaClient(BaseClient):
    """Бесплатный Gemma 4 через Gemini API. При перегрузке переключается на запасную модель."""

    name = "Gemma"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    MODELS = ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]

    async def stream(self, prompt, history=None):
        contents = [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history or []]
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        headers = {"x-goog-api-key": self.api_key}
        models = [self.model] + [m for m in self.MODELS if m != self.model]

        for i, model in enumerate(models):
            cfg = {"temperature": 0.9, "maxOutputTokens": 4096}
            if model == "gemma-4-31b-it":
                cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}  # отключаем скрытые «размышления»
            body = {"systemInstruction": {"parts": [{"text": self.system_prompt}]},
                    "contents": contents, "generationConfig": cfg}
            async with self._http.stream("POST", self.URL.format(model=model), json=body, headers=headers) as resp:
                if resp.status_code in RETRY_CODES and i < len(models) - 1:
                    log.warning("Gemma %s (%s), переключаюсь на запасную модель", resp.status_code, model)
                    continue
                if resp.status_code != 200:
                    raise LLMError(f"Gemma HTTP {resp.status_code}: {(await resp.aread())[:300]!r}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    chunk = json.loads(line[5:])
                    for cand in chunk.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            if not part.get("thought") and part.get("text"):
                                yield part["text"]
                return


def make_client(provider: str, keys: dict, models: dict, system_prompt: str) -> BaseClient:
    if provider == "deepseek":
        return DeepSeekClient(keys["deepseek"], models["deepseek"], system_prompt)
    return GemmaClient(keys["gemma"], models["gemma"], system_prompt)
