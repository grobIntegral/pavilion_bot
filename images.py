"""Генерация картинок фасада через бесплатный Pollinations.ai (без ключа, 1 картинка / 45 с)."""

import asyncio
import logging
import random
import re
import time
import urllib.parse

import httpx

log = logging.getLogger(__name__)

URL = "https://image.pollinations.ai/prompt/{prompt}"
FREE_INTERVAL = 46  # секунд между картинками на бесплатном тарифе


class ImageError(Exception):
    pass


class ImageGenerator:
    def __init__(self, token: str = ""):
        self.token = token  # необязательный ключ Pollinations — снимает лимит
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(150, connect=15), follow_redirects=True)
        self._lock = asyncio.Lock()
        self._last = 0.0

    def wait_time(self) -> int:
        """Сколько секунд ждать до следующей картинки (для сообщения пользователю)."""
        if self.token:
            return 0
        return max(0, int(self._last + FREE_INTERVAL - time.monotonic()))

    async def generate(self, prompt: str, width: int = 1024, height: int = 768) -> bytes:
        async with self._lock:  # картинки рисуются по очереди
            for attempt in range(3):
                if not self.token:
                    delay = self._last + FREE_INTERVAL - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                params = {"width": width, "height": height, "nologo": "true", "seed": random.randint(1, 10**6)}
                headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
                url = URL.format(prompt=urllib.parse.quote(prompt[:900]))
                resp = await self._http.get(url, params=params, headers=headers)
                self._last = time.monotonic()
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                    return resp.content
                log.warning("Pollinations %s: %s", resp.status_code, resp.text[:200])
                if resp.status_code in (402, 429, 500, 502, 503) and attempt < 2:
                    m = re.search(r"Retry after (\d+)s", resp.text)
                    await asyncio.sleep(int(m.group(1)) + 1 if m else 10)
                    continue
                break
        raise ImageError(f"Pollinations HTTP {resp.status_code}")

    async def close(self):
        await self._http.aclose()
