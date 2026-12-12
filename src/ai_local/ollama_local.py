"""Cliente Ollama local con pool HTTP reutilizable, límite de concurrencia y timeout."""

import asyncio
import json
import time
from typing import AsyncIterator, Optional
import httpx

from src.core.errors import DependencyUnavailableError, OperationTimeoutError
from src.interfaces.ai import AIRequest, AIResponse


class LocalOllamaClient:
    """Ejecuta inferencia LLM local en CPU/RAM sobre Ollama (127.0.0.1:11434)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b",
        timeout_s: float = 15.0,
        max_concurrency: int = 1,
        num_ctx: int = 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self._sem = asyncio.Semaphore(max_concurrency)
        self._http: Optional[httpx.AsyncClient] = None

    def active_device(self) -> str:
        return "cpu"

    async def start(self) -> None:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_s)

    async def stop(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def health(self) -> bool:
        if self._http is None:
            return False
        try:
            resp = await self._http.get("/api/tags", timeout=3.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def warm_up(self) -> None:
        """Precarga el modelo en RAM al arranque para evitar latencia fría en el primer turno."""
        try:
            await self.generate(AIRequest(prompt="Hola"))
        except Exception:
            pass

    def _build_payload(self, request: AIRequest, *, stream: bool) -> dict:
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {"num_ctx": self.num_ctx, "num_predict": 96, "temperature": 0.4},
        }

    async def generate(self, request: AIRequest) -> AIResponse:
        if self._http is None:
            await self.start()
        assert self._http is not None

        payload = self._build_payload(request, stream=False)

        async with self._sem:
            t0 = time.perf_counter()
            try:
                resp = await self._http.post("/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = str(data.get("message", {}).get("content", "")).strip()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return AIResponse(
                    text=text,
                    model=self.model,
                    source="local",
                    latency_ms=latency_ms,
                    used_fallback=False,
                )
            except httpx.TimeoutException as exc:
                raise OperationTimeoutError("Timeout en Ollama local", timeout_s=self.timeout_s) from exc
            except Exception as exc:
                raise DependencyUnavailableError(f"Ollama local no disponible: {exc}", dependency="local_ollama") from exc

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[str]:
        """Genera tokens en streaming desde Ollama local."""
        if self._http is None:
            await self.start()
        assert self._http is not None

        payload = self._build_payload(request, stream=True)
        async with self._sem:
            try:
                async with self._http.stream("POST", "/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        chunk = str(data.get("message", {}).get("content", ""))
                        if chunk:
                            yield chunk
                        if data.get("done"):
                            break
            except httpx.TimeoutException as exc:
                raise OperationTimeoutError("Timeout en Ollama local", timeout_s=self.timeout_s) from exc
            except Exception as exc:
                raise DependencyUnavailableError(f"Ollama local no disponible: {exc}", dependency="local_ollama") from exc

