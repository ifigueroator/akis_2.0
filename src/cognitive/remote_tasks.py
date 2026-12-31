"""Cliente LLM remoto (Odonato Ollama) y gestor de tareas asíncronas con circuit breaker."""

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import json
import time
from typing import AsyncIterator, Dict, Optional
from uuid import uuid4
import httpx

from src.core.errors import DependencyUnavailableError, OperationTimeoutError
from src.core.events import BoundedEventBus, Event, EventPriority
from src.core.logging import get_logger
from src.interfaces.ai import AIRequest, AIResponse, IRemoteAIClient

logger = get_logger("cognitive.remote_tasks")


class RemoteTaskState(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class RemoteTaskRecord:
    task_id: str
    person_id: Optional[str]
    prompt: str
    state: RemoteTaskState = RemoteTaskState.PENDING
    response_text: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.monotonic)
    session_id: Optional[str] = None


class RemoteOdonatoLLMClient:
    """Cliente hacia Ollama en Odonato (192.168.1.35:11434) con timeout y circuit breaker."""

    def __init__(
        self,
        base_url: str = "http://192.168.1.35:11434",
        model: str = "gemma3:4b-it-qat",
        timeout_s: float = 30.0,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._http: Optional[httpx.AsyncClient] = None
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    async def start(self) -> None:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_s, trust_env=False)

    async def stop(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def generate(self, request: AIRequest) -> AIResponse:
        if self.is_circuit_open():
            raise DependencyUnavailableError("Circuit breaker abierto para Odonato LLM", dependency="odonato_llm")
        if self._http is None:
            await self.start()
        assert self._http is not None

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        user_msg: dict = {"role": "user", "content": request.prompt}
        if request.images:
            user_msg["images"] = list(request.images)
        messages.append(user_msg)

        t0 = time.perf_counter()
        try:
            resp = await self._http.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.4},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("message", {}).get("content", "")).strip()
            self._consecutive_failures = 0
            return AIResponse(
                text=text,
                model=self.model,
                source="odonato",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except httpx.TimeoutException as exc:
            self._record_failure()
            raise OperationTimeoutError("Timeout en Odonato LLM remoto", timeout_s=self.timeout_s) from exc
        except Exception as exc:
            self._record_failure()
            raise DependencyUnavailableError(f"Odonato LLM no disponible: {exc}", dependency="odonato_llm") from exc

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[str]:
        """Genera tokens en streaming desde Odonato LLM (/api/chat con stream=True)."""
        if self.is_circuit_open():
            raise DependencyUnavailableError("Circuit breaker abierto para Odonato LLM", dependency="odonato_llm")
        if self._http is None:
            await self.start()
        assert self._http is not None

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        user_msg: dict = {"role": "user", "content": request.prompt}
        if request.images:
            user_msg["images"] = list(request.images)
        messages.append(user_msg)

        try:
            async with self._http.stream(
                "POST",
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": 0.4},
                },
            ) as resp:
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
            self._consecutive_failures = 0
        except httpx.TimeoutException as exc:
            self._record_failure()
            raise OperationTimeoutError("Timeout en Odonato LLM remoto", timeout_s=self.timeout_s) from exc
        except Exception as exc:
            self._record_failure()
            raise DependencyUnavailableError(f"Odonato LLM no disponible: {exc}", dependency="odonato_llm") from exc

    async def embed_text(self, text: str) -> list[float]:
        return []

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._circuit_open_until = time.monotonic() + self.cooldown_s
            logger.warning(f"Circuit breaker abierto para Odonato LLM por {self.cooldown_s}s")


class RemoteTaskManager:
    """Ejecuta consultas remotas en segundo plano sin bloquear voz ni funciones locales."""

    def __init__(self, remote_ai: IRemoteAIClient, bus: BoundedEventBus, max_active_tasks: int = 4) -> None:
        self.remote_ai = remote_ai
        self.bus = bus
        self.max_active_tasks = max_active_tasks
        self._tasks: Dict[str, asyncio.Task[None]] = {}
        self.records: Dict[str, RemoteTaskRecord] = {}
        self.max_completed_records = 64

    def pending_records(
        self,
        person_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> list[RemoteTaskRecord]:
        """Devuelve las consultas remotas aún en curso (filtradas por usuario/sesión si aplica)."""
        return [
            r
            for r in self.records.values()
            if r.state == RemoteTaskState.PENDING
            and (person_id is None or r.person_id == person_id)
            and (session_id is None or r.session_id == session_id)
        ]

    def pending_count(self) -> int:
        return sum(1 for r in self.records.values() if r.state == RemoteTaskState.PENDING)

    async def submit(self, request: AIRequest, *, session_id: Optional[str] = None) -> str:
        active = sum(1 for t in self._tasks.values() if not t.done())
        if active >= self.max_active_tasks:
            raise DependencyUnavailableError("Demasiadas consultas remotas activas", dependency="remote_task_manager")

        finished = [tid for tid, rec in self.records.items() if rec.state != RemoteTaskState.PENDING and tid not in self._tasks]
        for tid in finished[:max(0, len(finished) - self.max_completed_records + 1)]:
            self.records.pop(tid, None)
        task_id = uuid4().hex[:10]
        rec = RemoteTaskRecord(
            task_id=task_id,
            person_id=request.person_id,
            prompt=request.prompt,
            session_id=session_id,
        )
        self.records[task_id] = rec
        self._tasks[task_id] = asyncio.create_task(self._run_task(task_id, request), name=f"akis-remote-{task_id}")
        self._tasks[task_id].add_done_callback(lambda task: self._task_done(task_id, task))
        return task_id

    def _task_done(self, task_id: str, task: asyncio.Task) -> None:
        self._tasks.pop(task_id, None)
        if not task.cancelled():
            task.exception()  # Consume excepciones de publicación.

    async def wait_result(self, task_id: str) -> Optional[RemoteTaskRecord]:
        task = self._tasks.get(task_id)
        if task:
            await asyncio.shield(task)
        return self.records.get(task_id)

    async def cancel(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is not None and not task.done():
            task.cancel()
            rec = self.records[task_id]
            rec.state = RemoteTaskState.CANCELLED
            await asyncio.gather(task, return_exceptions=True)
            return True
        return False

    async def cancel_all(self) -> None:
        tasks = list(self._tasks.items())
        for tid, task in tasks:
            if not task.done():
                self.records[tid].state = RemoteTaskState.CANCELLED
                task.cancel()
        await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)

    async def _run_task(self, task_id: str, request: AIRequest) -> None:
        rec = self.records[task_id]
        try:
            resp = await self.remote_ai.generate(request)
            rec.state = RemoteTaskState.COMPLETED
            rec.response_text = resp.text
            await self.bus.publish(
                Event(
                    topic="REMOTE_QUERY_COMPLETED",
                    payload={
                        "task_id": task_id,
                        "person_id": request.person_id,
                        "session_id": rec.session_id,
                        "text": resp.text,
                        "source": "odonato",
                        "model": resp.model,
                    },
                    priority=EventPriority.NORMAL,
                )
            )
        except asyncio.CancelledError:
            rec.state = RemoteTaskState.CANCELLED
            raise
        except Exception as exc:
            rec.state = RemoteTaskState.FAILED
            rec.error = str(exc)
            await self.bus.publish(
                Event(
                    topic="REMOTE_QUERY_FAILED",
                    payload={
                        "task_id": task_id,
                        "person_id": request.person_id,
                        "session_id": rec.session_id,
                        "error": str(exc),
                    },
                    priority=EventPriority.NORMAL,
                )
            )

