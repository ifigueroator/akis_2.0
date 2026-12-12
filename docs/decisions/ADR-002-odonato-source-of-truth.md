# ADR-002: Odonato como fuente de verdad sin modificar su base de datos

- **Estado**: Aceptado (Fase 1)
- **Contexto**: La auditoría de Fase 0 confirmó que `odonato_db` (PostgreSQL 16.15 + pgvector 0.8.7 en `192.168.1.35:5432`) está en producción compartida con la app web/API de Odonato (`apps/api`).
- **Decisión**: `odonato_db` es la fuente de verdad para identidades, embeddings oficiales y perfiles cognitivos, pero **no se realizarán migraciones ni cambios DDL en `odonato_db`**. Todo estado local de AKIS y su sincronización offline residirá en `data/akis_cache.db` (SQLite reconstruible).
- **Consecuencias**: Las interfaces `IOdonatoClient`, `ICacheStore` y `ISyncRepository` operan respetando estrictamente las tablas y endpoints existentes en Odonato.

