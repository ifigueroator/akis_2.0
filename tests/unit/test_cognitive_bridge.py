from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

from src.biometrics.session import ActiveSession
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.context_builder import ContextBuilder
from src.core.errors import SecurityBoundaryError
from src.interfaces.biometrics import IdentityState
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue


async def test_cognitive_bridge_isolates_users_and_guests(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)

    try:
        await cache.upsert_users(
            [
                {"id": "u-alice", "display_name": "Alice", "role": "user", "is_active": True},
                {"id": "u-bob", "display_name": "Bob", "role": "user", "is_active": True},
            ]
        )
        await cache.upsert_cognitive_profiles(
            [
                {
                    "user_id": "u-alice",
                    "bio_summary": "Le gusta la jardinería",
                    "preferred_tone": "warm",
                    "verbosity_level": 2,
                    "facts": ["Vive en Valparaíso"],
                    "negative_guidelines": ["No hablar de fútbol"],
                    "is_learning_paused": False,
                },
                {
                    "user_id": "u-bob",
                    "bio_summary": "Prefiere respuestas técnicas",
                    "preferred_tone": "concise",
                    "verbosity_level": 1,
                    "facts": ["Ingeniero jubilado"],
                    "negative_guidelines": [],
                    "is_learning_paused": True,
                },
            ]
        )
        await cache.upsert_robot_memories(
            [
                {"id": "m1", "user_id": "u-alice", "memory_text": "Regar las plantas los martes"},
                {"id": "m2", "user_id": "u-bob", "memory_text": "Revisar presión arterial a las 9"},
            ]
        )

        bridge = CognitiveContextBridge(cache=cache, outbox=outbox, remote=None)
        builder = ContextBuilder()
        exp = datetime.now(timezone.utc) + timedelta(minutes=5)

        # Invitado / None -> cero fuga de datos
        guest_ctx = await bridge.resolve_context(None, "plantas")
        assert guest_ctx.person_id == "guest"
        assert guest_ctx.memories == []
        assert "Alice" not in builder.build_system_prompt(guest_ctx)

        # Sesión Alice -> solo perfil y memorias de Alice
        sess_alice = ActiveSession("u-alice", "Alice", "user", IdentityState.AUTHENTICATED, exp)
        ctx_alice = await bridge.resolve_context(sess_alice, "plantas")
        prompt_alice = builder.build_system_prompt(ctx_alice, user_name="Alice")
        assert "jardinería" in prompt_alice
        assert "Regar las plantas" in prompt_alice
        assert "presión arterial" not in prompt_alice

        # Consentimiento obligatorio y learning_paused respetado
        with pytest.raises(SecurityBoundaryError):
            await bridge.record_memory(sess_alice, "Dato privado", consent_granted=False)

        eid = await bridge.record_memory(sess_alice, "Le gusta el té verde", consent_granted=True)
        assert len(eid) > 0

        sess_bob = ActiveSession("u-bob", "Bob", "user", IdentityState.AUTHENTICATED, exp)
        with pytest.raises(SecurityBoundaryError):
            await bridge.record_memory(sess_bob, "Nuevo dato", consent_granted=True)
    finally:
        await cache.close()

