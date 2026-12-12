from pathlib import Path
from unittest.mock import AsyncMock

from src.speech.stt_whisper import WhisperCliSTT
from src.speech.tts_piper import PiperTTS, read_piper_sample_rate


async def test_whisper_stt_transcribes_and_cleans_temp_wav(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "ggml-tiny.bin"
    model.write_bytes(b"fake")
    stt = WhisperCliSTT(binary="whisper-cli", model_path=model)

    async def fake_run(wav_path: str, language: str) -> str:
        assert Path(wav_path).exists()
        assert language == "es"
        return "Hola Akis, qué hora es"

    monkeypatch.setattr(stt, "_run_whisper", fake_run)
    text = await stt.transcribe(b"\x01\x00" * 1600, sample_rate=16000, language="es")
    assert text == "Hola Akis, qué hora es"
    assert stt.last_latency_ms >= 0.0


async def test_piper_tts_reads_sample_rate_and_speaks(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "es_AR.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "es_AR.onnx.json").write_text('{"audio": {"sample_rate": 22050}}', encoding="utf-8")
    assert read_piper_sample_rate(model) == 22050

    tts = PiperTTS(model_path=model)
    monkeypatch.setattr(tts, "synthesize_raw", AsyncMock(return_value=b"\x00\x01" * 100))

    class _FakeAplay:
        returncode = 0

        async def communicate(self, input=None):
            return (b"", b"")

        def kill(self):
            pass

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        return _FakeAplay()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    await tts.speak("Buenos días")
    assert tts.is_speaking() is False

