"""Síntesis de voz local con Piper TTS y cancelación inmediata (barge-in)."""

import asyncio
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys
import time
from typing import Optional, Sequence

from src.core.logging import get_logger

logger = get_logger("speech.tts")

_MD_DECORATION_RE = re.compile(r"[*_`~#>|]+")
_BULLET_RE = re.compile(r"(?m)^\s*[-•]\s+")
_OPEN_BRACKETS_RE = re.compile(r"[(\[{¡¿\"«»'“”‘’]+")
_CLOSE_BRACKETS_RE = re.compile(r"[)\]}]+")
_PAUSE_PUNCT_RE = re.compile(r"[:;/—–]+")
_MULTI_PUNCT_RE = re.compile(r"([.!?])\1+")
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_tts_text(text: str) -> str:
    """Limpia markdown, símbolos y signos de puntuación que Piper lee en voz alta."""
    clean = text.strip()
    if not clean:
        return ""
    clean = _BULLET_RE.sub("", clean)
    clean = _MD_DECORATION_RE.sub("", clean)
    clean = _OPEN_BRACKETS_RE.sub("", clean)
    clean = _CLOSE_BRACKETS_RE.sub(",", clean)
    clean = _PAUSE_PUNCT_RE.sub(", ", clean)
    clean = _MULTI_PUNCT_RE.sub(r"\1", clean)
    clean = re.sub(r"\s+([,.!?])", r"\1", clean)
    clean = re.sub(r",(\s*,)+", ",", clean)
    clean = _WHITESPACE_RE.sub(" ", clean).strip(" ,")
    return clean


def read_piper_sample_rate(model_path: Path, default: int = 22050) -> int:
    cfg_path = Path(f"{model_path}.json")
    if not cfg_path.exists():
        return default
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return int(data.get("audio", {}).get("sample_rate", default))
    except Exception:
        return default


class PiperTTS:
    """Ejecuta Piper TTS canalizado a ALSA (aplay) con cancelación limpia."""

    def __init__(
        self,
        model_path: Path | str = Path("models/es_AR-daniela-high.onnx"),
        playback_device: str = "plughw:CARD=J10,DEV=0",
        fallback_playback_device: Optional[str] = "plughw:CARD=rockchipes8388,DEV=0",
        piper_binary: str = "piper",
        aplay_binary: str = "aplay",
        timeout_s: float = 20.0,
        persistent: bool = True,
        python_binary: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.playback_device = playback_device
        self.fallback_playback_device = fallback_playback_device
        self.piper_binary = piper_binary
        self.aplay_binary = aplay_binary
        self.timeout_s = timeout_s
        self.persistent = persistent
        self.python_binary = python_binary or self._resolve_worker_python(piper_binary)
        self.sample_rate = read_piper_sample_rate(self.model_path)
        self.last_latency_ms: float = 0.0

        self._speaking = False
        self._piper_proc: Optional[asyncio.subprocess.Process] = None
        self._worker_proc: Optional[asyncio.subprocess.Process] = None
        self._worker_lock = asyncio.Lock()
        self._aplay_proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._pcm_cache: dict[str, bytes] = {}
        self._pcm_cache_max = 64

    @staticmethod
    def _resolve_worker_python(piper_binary: str) -> Optional[str]:
        p = Path(piper_binary)
        if p.parent != Path("."):
            candidate = p.parent / "python"
            if candidate.exists():
                return str(candidate)
        if importlib.util.find_spec("piper") is not None:
            return sys.executable
        return None

    async def start(self) -> None:
        """Precarga el worker persistente de Piper en memoria si está disponible."""
        if not self.persistent or not self.python_binary or not self.model_path.exists():
            return
        async with self._worker_lock:
            await self._ensure_worker()

    async def preload_phrases(self, phrases: Sequence[str]) -> int:
        """Pre-sintetiza frases frecuentes en RAM para reproducción en 0 ms."""
        loaded = 0
        for phrase in phrases:
            clean = phrase.strip()
            if not clean or clean in self._pcm_cache or len(self._pcm_cache) >= self._pcm_cache_max:
                continue
            try:
                pcm = await self.synthesize_raw(clean)
                if pcm:
                    self._pcm_cache[clean] = pcm
                    loaded += 1
            except Exception as exc:
                logger.warning(f"No se pudo precargar frase TTS '{clean[:24]}': {exc}")
        if loaded:
            logger.info(f"PiperTTS cache en RAM: {loaded} frases precargadas")
        return loaded

    async def stop(self) -> None:
        """Detiene el worker persistente de Piper."""
        await self.cancel()
        await self._kill_worker()

    async def _kill_worker(self) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await proc.wait()
            except Exception:
                pass

    async def _ensure_worker(self) -> Optional[asyncio.subprocess.Process]:
        if not self.persistent or not self.python_binary:
            return None
        if self._worker_proc is not None and self._worker_proc.returncode is None:
            return self._worker_proc

        worker_script = Path(__file__).with_name("piper_worker.py")
        if not worker_script.exists():
            return None

        proc = await asyncio.create_subprocess_exec(
            self.python_binary,
            "-u",
            str(worker_script),
            "--model",
            str(self.model_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            ready_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=self.timeout_s)
            ready = json.loads(ready_raw.decode("utf-8", errors="ignore"))
            if not ready.get("ready"):
                raise RuntimeError("Worker Piper no reportó ready")
            if "sample_rate" in ready:
                self.sample_rate = int(ready["sample_rate"])
            self._worker_proc = proc
            logger.info(f"PiperTTS persistente cargado en memoria ({self.model_path.name}, {self.sample_rate}Hz)")
            return proc
        except Exception as exc:
            logger.warning(f"No se pudo iniciar worker persistente Piper (usando CLI): {exc}")
            if proc.returncode is None:
                proc.kill()
                try:
                    await proc.wait()
                except Exception:
                    pass
            return None

    async def _synthesize_via_worker(self, clean_text: str) -> Optional[bytes]:
        async with self._worker_lock:
            proc = await self._ensure_worker()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None
            try:
                payload = (json.dumps({"text": clean_text}, ensure_ascii=False) + "\n").encode("utf-8")
                proc.stdin.write(payload)
                await asyncio.wait_for(proc.stdin.drain(), timeout=self.timeout_s)
                header = await asyncio.wait_for(proc.stdout.readexactly(4), timeout=self.timeout_s)
                (pcm_len,) = struct.unpack(">I", header)
                if not 0 < pcm_len <= 16 * 1024 * 1024:
                    raise ValueError("Longitud PCM inválida")
                return await asyncio.wait_for(proc.stdout.readexactly(pcm_len), timeout=self.timeout_s)
            except asyncio.CancelledError:
                await self._kill_worker()
                raise
            except Exception as exc:
                logger.warning(f"Error en worker Piper persistente, reiniciando/respaldo CLI: {exc}")
                await self._kill_worker()
                return None

    def is_speaking(self) -> bool:
        return self._speaking

    async def synthesize_raw(self, text: str) -> bytes:
        """Genera audio PCM16 crudo sin reproducir (útil para benchmarks y pruebas)."""
        clean_text = sanitize_tts_text(text)
        if not clean_text:
            return b""
        cached = self._pcm_cache.get(clean_text) or self._pcm_cache.get(text.strip())
        if cached is not None:
            self.last_latency_ms = 0.0
            return cached
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo Piper no encontrado: {self.model_path}")

        t0 = time.perf_counter()
        worker_pcm = await self._synthesize_via_worker(clean_text)
        if worker_pcm is not None:
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return worker_pcm

        proc = await asyncio.create_subprocess_exec(
            self.piper_binary,
            "--model",
            str(self.model_path),
            "--output-raw",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._piper_proc = proc
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=(clean_text + "\n").encode("utf-8")),
                timeout=self.timeout_s,
            )
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode != 0:
                raise RuntimeError(f"piper fallo ({proc.returncode}): {stderr.decode('utf-8', errors='ignore')}")
            return stdout
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            self._piper_proc = None

    async def _play_pcm(self, raw_audio: bytes, sample_rate: int) -> None:
        devices = [self.playback_device, self.playback_device]
        if self.fallback_playback_device and self.fallback_playback_device != self.playback_device:
            devices.append(self.fallback_playback_device)

        play_timeout = max(self.timeout_s, (len(raw_audio) / max(1, sample_rate * 2)) + 8.0)
        for idx, dev in enumerate(devices):
            aplay = await asyncio.create_subprocess_exec(
                self.aplay_binary,
                "-q",
                "-D",
                dev,
                "-r",
                str(sample_rate),
                "-f",
                "S16_LE",
                "-c",
                "1",
                "-t",
                "raw",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            self._aplay_proc = aplay
            try:
                stdin_pipe = getattr(aplay, "stdin", None)
                stderr_pipe = getattr(aplay, "stderr", None)
                if stdin_pipe is not None:
                    try:
                        stdin_pipe.write(raw_audio)
                        await asyncio.wait_for(stdin_pipe.drain(), timeout=play_timeout)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        try:
                            stdin_pipe.close()
                        except Exception:
                            pass
                    _, stderr_bytes = await asyncio.wait_for(
                        asyncio.gather(
                            aplay.wait(),
                            stderr_pipe.read() if stderr_pipe is not None else asyncio.sleep(0, result=b""),
                        ),
                        timeout=play_timeout,
                    )
                    stderr = stderr_bytes if isinstance(stderr_bytes, bytes) else b""
                else:
                    _, stderr = await asyncio.wait_for(aplay.communicate(input=raw_audio), timeout=play_timeout)
            except (BrokenPipeError, ConnectionResetError):
                if aplay.returncode is None:
                    aplay.kill()
                try:
                    await aplay.wait()
                except Exception:
                    pass
                self._aplay_proc = None
                return
            except BaseException:
                if aplay.returncode is None:
                    aplay.kill()
                    try:
                        await aplay.wait()
                    except Exception:
                        pass
                self._aplay_proc = None
                raise
            if aplay.returncode == 0:
                return
            if not self._speaking and self._aplay_proc is None:
                return
            err_txt = stderr.decode("utf-8", errors="ignore").strip()
            logger.warning(f"aplay fallo en {dev} ({aplay.returncode}): {err_txt}")
            if idx == 0 and dev == self.playback_device:
                await asyncio.sleep(0.15)
        raise RuntimeError("No se pudo reproducir audio en ningún dispositivo ALSA")

    async def play_raw(self, raw_audio: bytes, sample_rate: int = 16000) -> None:
        """Reproduce PCM16 crudo de forma inmediata (ej. tono de confirmación)."""
        if not raw_audio or self._speaking:
            return
        async with self._lock:
            await self._play_pcm(raw_audio, sample_rate)

    async def speak(self, text: str, *, interruptible: bool = True) -> None:
        if not text.strip():
            return
        async with self._lock:
            self._speaking = True
            try:
                raw_audio = await self.synthesize_raw(text)
                if not raw_audio or not self._speaking:
                    return
                await self._play_pcm(raw_audio, self.sample_rate)
            except asyncio.CancelledError:
                await self.cancel()
                raise
            finally:
                self._aplay_proc = None
                self._speaking = False

    async def cancel(self) -> None:
        """Detiene inmediatamente síntesis y reproducción en curso."""
        self._speaking = False
        for proc in (self._aplay_proc, self._piper_proc):
            if proc is not None and proc.returncode is None:
                proc.kill()
                try:
                    await proc.wait()
                except Exception:
                    pass
        self._aplay_proc = None
        self._piper_proc = None
        # Si se canceló mientras sintetizaba en worker, reiniciar worker en la próxima síntesis
        if self._worker_proc is not None and self._worker_lock.locked():
            await self._kill_worker()

