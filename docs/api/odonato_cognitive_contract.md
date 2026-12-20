# Integración Cognitiva y Memoria Semántica — Fase 7

## Separación estricta de espacios vectoriales
- **Biometría facial**: `128D` (`@vladmandic/face-api`) en `users.face_embedding` / `user_face_encodings.face_encoding`.
- **Memoria semántica**: `1536D` (`qwen3-embedding:4b` en Ollama `192.168.1.35:11434`) en `robot_memories.embedding` (en `akis_cache.db`: `embedding_1536`).

## Reglas multiusuario y privacidad
1. `CognitiveContextBridge.resolve_context()` exige sesión activa (`KNOWN` o `AUTHENTICATED`) y filtra todas las consultas por `user_id = person_id` y `is_active = true`.
2. Los usuarios desconocidos o invitados reciben un prompt neutro (`person_id="guest"`) sin acceso a perfiles ni recuerdos.
3. Registrar nuevos recuerdos (`record_memory()`) requiere sesión `AUTHENTICATED`, consentimiento explícito (`consent_granted=True` o preferencia `auto_memory_consent=True` para guardado automático) y `is_learning_paused == False`.
4. La sincronización hacia `robot_memories` en `odonato_db` calcula embedding `1536D` vía Ollama e inserta con `ON CONFLICT (id) DO NOTHING` usando UUID determinístico cuando el usuario está activo y no tiene aprendizaje pausado.

