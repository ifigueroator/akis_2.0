# Detección Facial NPU y Biometría 128D — Fase 3

## 1. Detección facial en NPU (`RetinaFace_mobile320.rknn`)
- **Hardware verificado**: Radxa Rock 4D (`RK3576`), `librknnrt 2.3.0`, driver `rknpu 0.9.8`, `NPU_CORE_0`.
- **Entrada**: `RGB 320x320 uint8` (`NHWC`).
- **Salidas**: `loc (1, 4200, 4)`, `conf (1, 4200, 2)`, `landms (1, 4200, 10)` `float32`.
- **Anchors**: strides `(8, 16, 32)`, `min_sizes=((16, 32), (64, 128), (256, 512))`, total `4200` priors.

## 2. Reconocimiento facial 128D compatible con Odonato
- Los registros existentes en `odonato_db` (`users.face_embedding` con índice `vector_cosine_ops` y `user_face_encodings.face_encoding` con índice `vector_l2_ops`) fueron generados con `@vladmandic/face-api` (`128D`).
- Para no romper compatibilidad ni mezclar espacios vectoriales, AKIS 2.0 conserva `@vladmandic/face-api` vía `face_api_worker.js` + `FaceApiExtractor` con versionado estricto (`EmbeddingSpec`).

## 3. Reglas de decisión y estados
- Calidad insuficiente (`FaceQualityAssessor`) -> `LOW_QUALITY`.
- Liveness no verificado (`PassiveLivenessEvaluator`) -> `SPOOF_SUSPECTED`.
- Identificación 1:N exitosa -> `KNOWN` (no otorga autenticación).
- Verificación 1:1 + liveness exitoso -> `AUTHENTICATED`.
- Coincidencia ambigua o por debajo de umbral -> `UNKNOWN` / `REJECTED`.

