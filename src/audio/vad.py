"""Detección de actividad de voz (VAD) basada en energía RMS PCM16."""

import numpy as np


class EnergyVAD:
    """Detector de voz ligero en NumPy para audio PCM16 mono 16 kHz."""

    def __init__(self, rms_threshold: float = 450.0) -> None:
        if rms_threshold <= 0:
            raise ValueError("rms_threshold debe ser > 0")
        self.rms_threshold = rms_threshold

    @staticmethod
    def compute_rms(pcm_chunk: bytes) -> float:
        if len(pcm_chunk) < 2:
            return 0.0
        usable = len(pcm_chunk) - (len(pcm_chunk) % 2)
        samples = np.frombuffer(pcm_chunk[:usable], dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))

    @staticmethod
    def compute_voice_band_ratio(pcm_chunk: bytes, sample_rate: int = 16000) -> float:
        """Proporción de energía en la banda vocal humana (300-3400 Hz)."""
        if len(pcm_chunk) < 64:
            return 0.0
        usable = len(pcm_chunk) - (len(pcm_chunk) % 2)
        samples = np.frombuffer(pcm_chunk[:usable], dtype=np.int16).astype(np.float32)
        if samples.size < 32:
            return 0.0
        samples = samples - float(np.mean(samples))
        spec = np.abs(np.fft.rfft(samples)) ** 2
        total = float(np.sum(spec))
        if total <= 1e-6:
            return 0.0
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
        mask = (freqs >= 300.0) & (freqs <= 3400.0)
        return float(np.sum(spec[mask]) / total)

    @staticmethod
    def compute_zcr(pcm_chunk: bytes) -> float:
        if len(pcm_chunk) < 4:
            return 0.0
        usable = len(pcm_chunk) - (len(pcm_chunk) % 2)
        samples = np.frombuffer(pcm_chunk[:usable], dtype=np.int16)
        if samples.size < 2:
            return 0.0
        signs = samples >= 0
        crossings = np.count_nonzero(signs[1:] != signs[:-1])
        return float(crossings / (samples.size - 1))

    def has_speech_content(self, audio_pcm: bytes, sample_rate: int = 16000, min_voiced_s: float = 0.15) -> bool:
        """Compuerta rápida (<1 ms) previa a Whisper para descartar golpes o estática."""
        frame_bytes = max(320, int(sample_rate * 0.03) * 2)
        voiced_frames = 0
        min_frames = max(1, int(min_voiced_s / 0.03))
        for offset in range(0, len(audio_pcm) - frame_bytes + 1, frame_bytes):
            chunk = audio_pcm[offset : offset + frame_bytes]
            if self.compute_rms(chunk) < self.rms_threshold:
                continue
            ratio = self.compute_voice_band_ratio(chunk, sample_rate)
            zcr = self.compute_zcr(chunk)
            if (ratio >= 0.30 and zcr <= 0.45) or (ratio == 0.0 and zcr == 0.0):
                voiced_frames += 1
                if voiced_frames >= min_frames:
                    return True
        return False

    def is_speech(self, pcm_chunk: bytes, sample_rate: int = 16000) -> bool:
        return self.compute_rms(pcm_chunk) >= self.rms_threshold

