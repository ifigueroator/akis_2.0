import numpy as np

from src.audio.turn_manager import TurnState, VoiceTurnManager
from src.audio.vad import EnergyVAD


def _pcm_chunk(amplitude: int, samples: int = 480) -> bytes:
    arr = np.full(samples, amplitude, dtype=np.int16)
    return arr.tobytes()


def test_energy_vad_distinguishes_silence_and_speech() -> None:
    vad = EnergyVAD(rms_threshold=450.0)
    assert vad.is_speech(_pcm_chunk(10)) is False
    assert vad.is_speech(_pcm_chunk(1200)) is True


def test_turn_manager_completes_utterance_and_handles_barge_in() -> None:
    tm = VoiceTurnManager(sample_rate=16000, silence_timeout_s=0.12, min_speech_s=0.05, barge_in_frames=2)
    speech = _pcm_chunk(1200)
    silence = _pcm_chunk(10)

    # Inicio de habla
    assert tm.feed_chunk(speech, True, 0.03).completed_utterance is None
    assert tm.state == TurnState.LISTENING
    assert tm.feed_chunk(speech, True, 0.03).completed_utterance is None

    # Silencio hasta completar turno
    for _ in range(4):
        act = tm.feed_chunk(silence, False, 0.03)
    assert act.completed_utterance is not None
    assert tm.state == TurnState.PROCESSING

    # Barge-in mientras habla
    tm.set_speaking()
    assert tm.feed_chunk(speech, True, 0.03).barge_in is False
    barge = tm.feed_chunk(speech, True, 0.03)
    assert barge.barge_in is True
    assert tm.state == TurnState.LISTENING

