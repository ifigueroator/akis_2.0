# Contrato Biométrico Odonato <-> AKIS 2.0 (Fase 4)

## Regla de integridad de `odonato_db`
`odonato_db` (`192.168.1.35:5432`, PostgreSQL 16.15 + pgvector 0.8.7) es la **fuente de verdad**. AKIS 2.0 **no modifica su esquema ni ejecuta migraciones DDL** sobre Odonato.

## Tablas consumidas
- `users`: `id`, `display_name`, `role`, `is_active`, `face_embedding (vector(128))`, `updated_at`.
- `user_face_encodings`: `id`, `user_id`, `face_encoding (vector(128))`, `quality_score`, `source`, `created_at`.
- `reminders`: `id`, `user_id`, `kind`, `title`, `dosage_note`, `scheduled_hhmm`, `is_active` (solo lectura desde AKIS; gestionados exclusivamente por `admin` en Odonato).
- `biometric_access_logs`: inserción idempotente (`ON CONFLICT (id) DO NOTHING`) usando `event_id` UUID del Outbox local.

## Caché local (`data/akis_cache.db`) y operación offline
- Reconstruible íntegramente vía `BiometricSyncService.rebuild_cache()`.
- Cada registro sincronizado recibe `expires_at = synced_at + akis_offline_permission_ttl_s`.
- Si `is_active=false` o el usuario desaparece de Odonato, `purge_revoked_and_missing()` lo elimina inmediatamente de la caché local.
- Los eventos de auditoría generados offline se encolan en `outbox_events` y se envían al recuperar conectividad.

