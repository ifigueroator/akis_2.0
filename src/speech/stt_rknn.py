"""Motor STT híbrido en NPU (encoder.rknn + decoder ONNX) con respaldo whisper-cli."""

import asyncio
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time
from typing import Optional

from src.core.logging import get_logger
from src.interfaces.audio import ISTTEngine

logger = get_logger("speech.stt_rknn")


class HybridWhisperRknnSTT:
    """Transcribe PCM16 usando un worker persistente Whisper RKNN+ONNX y respaldo CPU."""

    def __init__(
        self,
        model_dir: Path | str = Path("/home/radxa/robot/models/whisper_rknn"),
        fallback_stt: Optional[ISTTEngine] = None,
        python_binary: Optional[str] = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.fallback_stt = fallback_stt
        self.python_binary = python_binary or self._resolve_worker_python()
        self.timeout_s = timeout_s
        self.last_latency_ms: float = 0.0
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _resolve_worker_python() -> Optional[str]:
        robot_py = Path("/home/radxa/robot/.venv/bin/python")
        if robot_py.exists():
            return str(robot_py)
        if importlib.util.find_spec("rknnlite") is not None and importlib.util.find_spec("onnxruntime") is not None:
            return sys.executable
        return None

    def _has_model_files(self) -> bool:
        required = ("encoder.rknn", "decoder_model.onnx", "decoder_with_past_model.onnx", "mel_80_filters.txt", "tokenizer.json")
        return self.model_dir.exists() and all((self.model_dir / name).exists() for name in required)

    async def start(self) -> None:
        if not self.python_binary or not self._has_model_files():
            return
        async with self._lock:
            await self._ensure_worker()

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await proc.wait()
            except Exception:
                pass

    async def _ensure_worker(self) -> Optional[asyncio.subprocess.Process]:
        if not self.python_binary or not self._has_model_files():
            return None
        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        worker_script = Path(__file__).with_name("whisper_rknn_worker.py")
        if not worker_script.exists():
            return None

        proc = await asyncio.create_subprocess_exec(
            self.python_binary,
            "-u",
            str(worker_script),
            "--model-dir",
            str(self.model_dir),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            ready = None
            for _ in range(16):
                ready_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=45.0)
                if not ready_raw:
                    break
                line = ready_raw.decode("utf-8", errors="ignore").strip()
                if line.startswith("{"):
                    ready = json.loads(line)
                    break
            if not ready or not ready.get("ready"):
                raise RuntimeError("Worker Whisper RKNN no reportó ready")
            self._proc = proc
            logger.info(f"HybridWhisperRknnSTT cargado en NPU: {self.model_dir}")
            return proc
        except Exception as exc:
            logger.warning(f"No se pudo iniciar worker Whisper RKNN (usando respaldo CPU): {exc}")
            if proc.returncode is None:
                proc.kill()
                try:
                    await proc.wait()
                except Exception:
                    pass
            return None

    async def transcribe(self, audio_pcm: bytes, sample_rate: int = 16000, language: str = "es") -> str:
        if not audio_pcm:
            return ""

        async with self._lock:
            t0 = time.perf_counter()
            proc = await self._ensure_worker()
            if proc is not None and proc.stdin is not None and proc.stdout is not None:
                try:
                    hdr = json.dumps(
                        {"language": language, "sample_rate": sample_rate, "pcm_len": len(audio_pcm)}
                    ).encode("utf-8")
                    proc.stdin.write(struct.pack(">I", len(hdr)))
                    proc.stdin.write(hdr)
                    proc.stdin.write(audio_pcm)
                    await asyncio.wait_for(proc.stdin.drain(), timeout=self.timeout_s)

                    resp_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=self.timeout_s)
                    resp = json.loads(resp_raw.decode("utf-8", errors="ignore"))
                    self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return str(resp.get("text", "")).strip()
                except asyncio.CancelledError:
                    await self.stop()
                    raise
                except Exception as exc:
                    logger.warning(f"Fallo STT NPU RKNN, usando respaldo CPU: {exc}")
                    await self.stop()

        if self.fallback_stt is not None:
            text = await self.fallback_stt.transcribe(audio_pcm, sample_rate=sample_rate, language=language)
            self.last_latency_ms = getattr(self.fallback_stt, "last_latency_ms", 0.0)
            return text
        raise RuntimeError("No hay motor STT NPU ni respaldo disponible")
