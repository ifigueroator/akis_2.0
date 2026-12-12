"""Puente asíncrono hacia face_api_worker.js para extraer embeddings 128D compatibles con Odonato."""

import asyncio
import base64
import json
from pathlib import Path
from typing import Optional
from uuid import uuid4

from src.core.logging import get_logger
from src.interfaces.biometrics import EmbeddingRecord

from .models import FACE_API_PREPROC_VERSION, FACE_API_SPEC_ID, FACE_API_SPEC_VERSION

logger = get_logger("biometrics.face_api")


class FaceApiExtractor:
    """Ejecuta @vladmandic/face-api en subproceso Node/WASM aislado sin bloquear el event loop."""

    def __init__(
        self,
        models_dir: Path | str,
        modules_dir: Path | str = "",
        node_binary: str = "node",
        timeout_s: float = 5.0,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.modules_dir = str(modules_dir) if modules_dir else ""
        self.node_binary = node_binary
        self.timeout_s = timeout_s
        self._worker_script = Path(__file__).with_name("face_api_worker.js")
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready and self._proc is not None and self._proc.returncode is None

    async def start(self) -> bool:
        if self.is_ready:
            return True
        if not self.models_dir.exists():
            logger.warning(f"Directorio de modelos face-api no existe: {self.models_dir}")
            return False

        args = [self.node_binary, str(self._worker_script), str(self.models_dir)]
        if self.modules_dir:
            args.append(self.modules_dir)

        self._proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if self._proc.stdout is None:
            return False
        try:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=15.0)
            info = json.loads(line.decode("utf-8"))
            self._ready = bool(info.get("ready"))
            logger.info(f"face_api_worker listo (backend={info.get('backend')})")
            return self._ready
        except Exception as exc:
            logger.error(f"Error iniciando face_api_worker: {exc}")
            await self.stop()
            return False

    async def extract(self, rgb_bytes: bytes, width: int, height: int) -> Optional[EmbeddingRecord]:
        if not self.is_ready or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            return None

        req_id = uuid4().hex[:8]
        payload = json.dumps(
            {
                "id": req_id,
                "rgb_base64": base64.b64encode(rgb_bytes).decode("ascii"),
                "width": width,
                "height": height,
            }
        ) + "\n"

        async with self._lock:
            self._proc.stdin.write(payload.encode("utf-8"))
            await self._proc.stdin.drain()
            raw_line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.timeout_s)

        if not raw_line:
            return None
        resp = json.loads(raw_line.decode("utf-8"))
        if not resp.get("ok") or not resp.get("found") or not resp.get("descriptor"):
            return None

        vec = tuple(float(x) for x in resp["descriptor"])
        if len(vec) != 128:
            return None

        return EmbeddingRecord(
            vector=vec,
            model_id=FACE_API_SPEC_ID,
            model_version=FACE_API_SPEC_VERSION,
            preprocessing_version=FACE_API_PREPROC_VERSION,
            dimension=128,
        )

    async def stop(self) -> None:
        self._ready = False
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

