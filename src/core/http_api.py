"""API HTTP mínima de AKIS 2.0 (/health, /akis/status y /akis/chat protegido por token)."""

from hmac import compare_digest
from typing import Any, Awaitable, Callable, Coroutine, Dict, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.ai_local.telemetry import SystemTelemetryReader


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    speak: bool = False


def create_akis_http_app(
    *,
    health_eval_fn: Callable[[], Coroutine[Any, Any, Dict[str, Any]]],
    chat_handler_fn: Optional[Callable[[str, bool], Awaitable[Dict[str, Any]]]] = None,
    api_token: str = "",
    telemetry: Optional[SystemTelemetryReader] = None,
) -> FastAPI:
    app = FastAPI(title="AKIS 2.0 API", version="2.0.0")
    tel = telemetry or SystemTelemetryReader()

    def _verify_token(x_akis_token: Optional[str]) -> None:
        if api_token:
            if not x_akis_token or not compare_digest(x_akis_token, api_token):
                raise HTTPException(status_code=401, detail="Token x-akis-token inválido")

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return await health_eval_fn()

    @app.get("/akis/status")
    async def akis_status(x_akis_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        snap = tel.read()
        health_data = await health_eval_fn()
        return {
            "version": "2.0.0",
            "robotics_enabled": False,
            "health": health_data,
            "telemetry": {
                "max_temp_c": snap.max_temp_c,
                "npu_temp_c": snap.npu_temp_c,
                "mem_available_mb": snap.mem_available_mb,
            },
        }

    @app.post("/akis/chat")
    async def akis_chat(
        body: ChatRequest,
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if chat_handler_fn is None:
            raise HTTPException(status_code=503, detail="Orquestador conversacional no activo")
        return await chat_handler_fn(body.text, body.speak)

    return app
