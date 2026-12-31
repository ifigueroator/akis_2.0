"""API HTTP mínima de AKIS 2.0 (/health, /kiosk, /akis/status, /akis/action, /akis/photos y /akis/chat)."""

import asyncio
import json
from hmac import compare_digest
from pathlib import Path
from typing import Any, Awaitable, Callable, Coroutine, Dict, List, Optional
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.ai_local.telemetry import SystemTelemetryReader
from src.core.kiosk_ui import KIOSK_HTML


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    speak: bool = False


class ActionRequest(BaseModel):
    action: str = Field(min_length=1, max_length=64)
    value: Any = None


class EnrollRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=40)
    images_b64: List[str] = Field(min_length=1, max_length=5)


def create_akis_http_app(
    *,
    health_eval_fn: Callable[[], Coroutine[Any, Any, Dict[str, Any]]],
    chat_handler_fn: Optional[Callable[[str, bool], Awaitable[Dict[str, Any]]]] = None,
    api_token: str = "",
    require_token: bool = False,
    backend_info_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    telemetry: Optional[SystemTelemetryReader] = None,
    kiosk_state_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    kiosk_action_fn: Optional[Callable[[str, Any], Awaitable[Dict[str, Any]]]] = None,
    photos_list_fn: Optional[Callable[[], List[str]]] = None,
    photo_path_fn: Optional[Callable[[str], Optional[Path]]] = None,
    tablet_frame_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    tablet_audio_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    tablet_audio_stream_fn: Optional[Callable[..., Any]] = None,
    enroll_fn: Optional[Callable[[str, List[str]], Awaitable[Dict[str, Any]]]] = None,
) -> FastAPI:
    if require_token and not api_token:
        raise ValueError("AKIS_API_TOKEN es obligatorio cuando la API HTTP escucha fuera de loopback")
    app = FastAPI(title="AKIS 2.0 API", version="2.0.0")
    tel = telemetry or SystemTelemetryReader()

    def _verify_token(x_akis_token: Optional[str], query_token: Optional[str] = None) -> None:
        if api_token:
            candidate = x_akis_token or query_token
            if not candidate or not compare_digest(candidate.encode("utf-8"), api_token.encode("utf-8")):
                raise HTTPException(status_code=401, detail="Token x-akis-token inválido")

    @app.get("/kiosk", response_class=HTMLResponse)
    async def kiosk_page() -> HTMLResponse:
        return HTMLResponse(
            content=KIOSK_HTML,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        health_data = await health_eval_fn()
        comps = health_data.get("components") or {}
        minimal_comps = {
            k: (v.get("state") if isinstance(v, dict) else str(v))
            for k, v in comps.items()
        }
        return {
            "status": health_data.get("status", "unknown"),
            "version": "2.0.0",
            "components": minimal_comps,
        }

    @app.get("/akis/status")
    async def akis_status(x_akis_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        snap = tel.read()
        health_data = await health_eval_fn()
        return {
            "version": "2.0.0",
            "robotics_enabled": False,
            "health": health_data,
            "backends": backend_info_fn() if backend_info_fn is not None else {},
            "telemetry": {
                "max_temp_c": snap.max_temp_c,
                "npu_temp_c": snap.npu_temp_c,
                "mem_available_mb": snap.mem_available_mb,
            },
            "kiosk": kiosk_state_fn() if kiosk_state_fn is not None else {},
        }

    @app.get("/akis/events")
    async def akis_events(
        request: Request,
        x_akis_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        _verify_token(x_akis_token, token)

        async def _stream():
            last_payload = ""
            ticks = 0
            while True:
                if await request.is_disconnected():
                    break
                snap = tel.read()
                payload_obj = {
                    "telemetry": {
                        "max_temp_c": snap.max_temp_c,
                        "npu_temp_c": snap.npu_temp_c,
                        "mem_available_mb": snap.mem_available_mb,
                    },
                    "kiosk": kiosk_state_fn() if kiosk_state_fn is not None else {},
                }
                payload = json.dumps(payload_obj, ensure_ascii=False)
                if payload != last_payload or ticks >= 5:
                    last_payload = payload
                    ticks = 0
                    yield f"data: {payload}\n\n"
                else:
                    ticks += 1
                await asyncio.sleep(0.4)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/akis/action")
    async def akis_action(
        body: ActionRequest,
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if kiosk_action_fn is None:
            raise HTTPException(status_code=503, detail="Control kiosko no activo")
        try:
            return await kiosk_action_fn(body.action, body.value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/akis/photos")
    async def akis_photos(x_akis_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        return {"photos": photos_list_fn() if photos_list_fn is not None else []}

    @app.get("/akis/photos/{filename}")
    async def akis_photo_file(
        filename: str,
        x_akis_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> FileResponse:
        _verify_token(x_akis_token, token)
        if photo_path_fn is None:
            raise HTTPException(status_code=404, detail="Galería no disponible")
        path = photo_path_fn(filename)
        if path is None:
            raise HTTPException(status_code=404, detail="Foto no encontrada")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/akis/chat")
    async def akis_chat(
        body: ChatRequest,
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if chat_handler_fn is None:
            raise HTTPException(status_code=503, detail="Orquestador conversacional no activo")
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="Texto vacío")
        return await chat_handler_fn(body.text.strip(), body.speak)

    @app.post("/akis/vision/frame")
    async def akis_vision_frame(
        request: Request,
        recognize: bool = Query(default=True),
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if tablet_frame_fn is None:
            raise HTTPException(status_code=503, detail="Visión remota no configurada")
        jpeg_bytes = await request.body()
        if not jpeg_bytes:
            raise HTTPException(status_code=400, detail="Frame vacío")
        try:
            return await tablet_frame_fn(jpeg_bytes, recognize=recognize)
        except TypeError:
            return await tablet_frame_fn(jpeg_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/akis/audio")
    async def akis_audio(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=48000),
        require_wake: bool = Query(default=False),
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if tablet_audio_fn is None:
            raise HTTPException(status_code=503, detail="Audio remoto no configurado")
        pcm_bytes = await request.body()
        if not pcm_bytes:
            raise HTTPException(status_code=400, detail="Audio vacío")
        try:
            return await tablet_audio_fn(pcm_bytes, sample_rate, require_wake=require_wake)
        except TypeError:
            return await tablet_audio_fn(pcm_bytes, sample_rate)

    @app.post("/akis/audio_stream")
    async def akis_audio_stream(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=48000),
        require_wake: bool = Query(default=False),
        x_akis_token: Optional[str] = Header(default=None),
    ) -> StreamingResponse:
        _verify_token(x_akis_token)
        if tablet_audio_stream_fn is None:
            raise HTTPException(status_code=503, detail="Streaming de audio remoto no configurado")
        pcm_bytes = await request.body()
        if not pcm_bytes:
            raise HTTPException(status_code=400, detail="Audio vacío")

        async def _ndjson():
            async for item in tablet_audio_stream_fn(pcm_bytes, sample_rate, require_wake=require_wake):
                yield json.dumps(item, ensure_ascii=False) + "\n"

        return StreamingResponse(
            _ndjson(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/akis/enroll")
    async def akis_enroll(
        body: EnrollRequest,
        x_akis_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_token(x_akis_token)
        if enroll_fn is None:
            raise HTTPException(status_code=503, detail="Enrolamiento no configurado")
        try:
            return await enroll_fn(body.display_name, body.images_b64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    return app
