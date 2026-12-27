"""Detector de voz Silero VAD ONNX con respaldo automático a EnergyVAD."""

import importlib.util
import json
import os
import select
import time
from pathlib import Path
import struct
import subprocess
import sys
import threading
from typing import Optional

from src.core.logging import get_logger

from .vad import EnergyVAD

logger = get_logger("audio.silero_vad")


class SileroVAD:
    """Ejecuta Silero VAD (ONNX) en worker persistente y delega a EnergyVAD si no está disponible."""

    def __init__(
        self,
        model_path: Path | str = Path("models/silero_vad.onnx"),
        threshold: float = 0.45,
        fallback_vad: Optional[EnergyVAD] = None,
        python_binary: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.fallback_vad = fallback_vad or EnergyVAD()
        self.python_binary = python_binary or self._resolve_python()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.RLock()
        self._disabled = False

    @staticmethod
    def _resolve_python() -> Optional[str]:
        robot_py = Path("/home/radxa/robot/.venv/bin/python")
        if robot_py.exists():
            return str(robot_py)
        if importlib.util.find_spec("onnxruntime") is not None:
            return sys.executable
        return None

    @staticmethod
    def _read_line(pipe, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        data = bytearray()
        while len(data) < 4096:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([pipe], [], [], remaining)[0]:
                raise TimeoutError("Silero worker no respondió")
            ch = os.read(pipe.fileno(), 1)
            if not ch or ch == b"\n":
                return data.decode("utf-8", errors="replace").strip()
            data.extend(ch)
        raise ValueError("Respuesta Silero demasiado larga")

    def _ensure_worker(self) -> Optional[subprocess.Popen[bytes]]:
        if self._disabled or not self.python_binary or not self.model_path.exists():
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        worker = Path(__file__).with_name("silero_vad_worker.py")
        if not worker.exists():
            self._disabled = True
            return None

        try:
            proc = subprocess.Popen(
                [self.python_binary, "-u", str(worker), "--model", str(self.model_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            assert proc.stdout is not None
            self._proc = proc
            ready_line = self._read_line(proc.stdout, 10.0)
            if not ready_line.startswith("{") or not json.loads(ready_line).get("ready"):
                raise RuntimeError("Silero VAD worker no reportó ready")
            self._proc = proc
            logger.info(f"SileroVAD ONNX activo ({self.model_path.name}, threshold={self.threshold})")
            return proc
        except Exception as exc:
            logger.warning(f"SileroVAD no disponible (usando EnergyVAD): {exc}")
            self._disabled = True
            self.close()
            return None

    def is_speech(self, pcm_chunk: bytes, sample_rate: int = 16000) -> bool:
        if not pcm_chunk:
            return False
        with self._lock:
            proc = self._ensure_worker()
            if proc is not None and proc.stdin is not None and proc.stdout is not None:
                try:
                    proc.stdin.write(struct.pack(">I", len(pcm_chunk)))
                    proc.stdin.write(pcm_chunk)
                    proc.stdin.flush()
                    line = self._read_line(proc.stdout, 0.5)
                    if line:
                        return float(line) >= self.threshold
                except Exception as exc:
                    logger.warning(f"Error en SileroVAD, usando respaldo EnergyVAD: {exc}")
                    self.close()
        return self.fallback_vad.is_speech(pcm_chunk, sample_rate)

    def has_speech_content(self, audio_pcm: bytes, sample_rate: int = 16000, min_voiced_s: float = 0.15) -> bool:
        return self.fallback_vad.has_speech_content(audio_pcm, sample_rate, min_voiced_s=min_voiced_s)

    def close(self) -> None:
        with self._lock:
            self._close_worker()

    def _close_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass

