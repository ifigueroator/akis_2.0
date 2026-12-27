"""Motor STT local ARM64 basado en whisper-cli (whisper.cpp)."""

import asyncio
import os
from pathlib import Path
import tempfile
import time
import wave

from src.core.errors import OperationTimeoutError
from src.core.logging import get_logger

logger = get_logger("speech.stt")


class WhisperCliSTT:
    """Transcribe audio PCM16 mono 16 kHz en español usando whisper-cli."""

    def __init__(
        self,
        binary: str = "/usr/local/bin/whisper-cli",
        model_path: Path | str = Path("models/ggml-base.bin"),
        threads: int = 4,
        timeout_s: float = 25.0,
    ) -> None:
        self.binary = binary
        self.model_path = Path(model_path)
        self.threads = threads
        self.timeout_s = timeout_s
        self.last_latency_ms: float = 0.0
        self._lock = asyncio.Lock()

    async def _run_whisper(self, wav_path: str, language: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            self.binary,
            "-m",
            str(self.model_path),
            "-l",
            language,
            "-t",
            str(self.threads),
            "-bo",
            "1",
            "-bs",
            "1",
            "-nt",
            "-np",
            "--prompt",
            "Robot, Odonato, Akis, hola.",
            "-f",
            wav_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout_s)
        except asyncio.CancelledError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise OperationTimeoutError("Timeout en whisper-cli STT", timeout_s=self.timeout_s) from exc

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"whisper-cli fallo ({proc.returncode}): {err_msg}")
        return stdout.decode("utf-8", errors="ignore").strip()

    async def transcribe(self, audio_pcm: bytes, sample_rate: int = 16000, language: str = "es") -> str:
        if not audio_pcm:
            return ""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo STT no encontrado: {self.model_path}")

        tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()
        try:
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_pcm)

            async with self._lock:
                t0 = time.perf_counter()
                text = await self._run_whisper(tmp_path, language)
                self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return text
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

