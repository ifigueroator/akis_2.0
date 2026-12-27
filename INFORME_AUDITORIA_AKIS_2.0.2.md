# Informe de auditoría técnica — AKIS 2.0.2

**Fecha:** 26 de diciembre de 2026  
**Entrada:** akis-2.0.1.zip (versión del archivo; el pyproject original declaraba 2.0.0-alpha.1).  
**Salida propuesta:** AKIS 2.0.2, revisión de estabilización previa a integración física.  
**Objetivo:** acompañamiento de adultos mayores, autonomía local-first, protección de datos cognitivos de Odonato y aprovechamiento seguro de la NPU de la Radxa ROCK 4D.

## 1. Dictamen ejecutivo

La arquitectura es una buena base: los contratos de hardware, módulos funcionales, colas acotadas, persistencia offline, reconocimiento versionado y degradación local permiten una evolución por fases. No recomiendo una reescritura completa. La prioridad es corregir fronteras de seguridad, consistencia transaccional y ciclo de vida antes de ampliar funcionalidades.

El repositorio contiene **79 módulos Python de aplicación** más configuración (9.859 líneas originales en src y config), 72 pruebas unitarias originales, pruebas de integración, rendimiento y hardware, un worker Node y documentos. Se preservaron todos los archivos fuente y documentos del proyecto; se excluyeron el entorno virtual ARM64 y los cachés de bytecode. La revisión no equivale a una certificación de calidad, seguridad clínica o conformidad normativa.

**Resultado de pruebas de esta revisión:** 89 aprobadas, 0 fallos en el conjunto ejecutado (87 unitarias, 1 integración simulada y 1 rendimiento), incluidas 15 regresiones nuevas. Un aviso de deprecación de la dependencia TestClient en el entorno del auditor. Los ensayos no usan la Radxa, el servidor real Odonato ni sensores físicos.

### Principales decisiones

- Se conserva el espacio facial 128D, el semántico 1536D y el esquema existente de Odonato.
- Se introduce almacenamiento de caché transaccional y sincronización autoritativa de galerías y perfiles cognitivos. Las migraciones aditivas solo son sobre SQLite.
- **KNOWN no autoriza detalles privados. AUTHENTICATED tiene vencimiento no renovable por conversación.** La autenticación facial 1:1 pasiva original queda bloqueada por defecto, con ajuste opt-in para ensayos.
- Se mantiene NPU/CPU con fallback. No se afirma uso de los 6 TOPS completos ni rendimiento físico medido en esta revisión.
- Se mantiene la robótica física para fase posterior. No se agrega firmware ni comandos de motores.
- No se integra aprendizaje por refuerzo todavía: el proyecto original tiene memoria y feedback conversacional, no un algoritmo de RL entrenado.

## 2. Mapa arquitectónico revisado

```mermaid
flowchart TD
    Config[config/settings.py] --> Main[src/main.py — composición y ciclo de vida]
    Main --> Core[core: eventos, supervisión y salud]
    Main --> Coord[coordinator: interacción]
    Cam[camera: GStreamer] --> Vision[vision: RetinaFace RKNN]
    Vision --> Face[biometrics: face-api 128D y calidad]
    Face --> Session[Identidad KNOWN / AUTHENTICATED]
    Session --> Coord
    Audio[audio: ALSA, VAD, turnos] --> STT[speech: Whisper RKNN / CPU]
    STT --> Core --> Coord
    Coord --> Orch[cognitive: router, memoria, contexto]
    Orch --> AI[ai_local: RKLLM NPU / Ollama CPU]
    Orch --> Bridge[cognitive bridge]
    Bridge --> Cache[(SQLite local)]
    Bridge --> Remote[Odonato: cliente cognitivo]
    Orch --> Tasks[Odonato LLM: tareas asíncronas]
    Remote --> Odo[(odonato_db + vector)]
    Cache --> Outbox[memory/outbox]
    Outbox --> Odo
    Coord --> Routines[routines: recordatorios]
    Routines --> Cache
    Coord --> Display[display: TFT / touch]
    Coord --> TTS[speech: Piper]
    Main --> Null[robotics: contrato nulo, sin actuadores]
```

## 3. Hallazgos, correcciones y gravedad

Gravedad: **crítica** = posible cruce de identidad/datos o decisión sensible errónea; **alta** = fallo de seguridad, pérdida de datos o indisponibilidad relevante; **media** = fiabilidad, mantenimiento y observabilidad. «Mitigado» significa que queda trabajo o validación real.

| ID | Gravedad | Hallazgo en el código recibido (localizador) | Acción y estado |
|---|---|---|---|
| BIO-01 | Crítica | `coordinator._vision_loop` llama a `sessions.touch()`, método inexistente, y silencia la excepción; la identidad podía quedar desactualizada. | Corregido: refresh válido, caducidad y limpieza ante ausencia/ambigüedad. |
| BIO-02 | Crítica | `biometrics/session.refresh_current` renovaba AUTHENTICATED mediante conversación sin nueva prueba. | Corregido: tiempo máximo de autenticación, limpieza de decisiones fallidas y control de roles. |
| BIO-03 | Crítica | `liveness.evaluate_sync` aprobaba el primer fotograma con textura, sin señal temporal. 1:1 utilizaba prueba pasiva y un rostro posiblemente diferente. | Mitigado: primer frame no aprueba; se exige exactamente un rostro, frame reciente y se deshabilita vía pasiva 1:1 por defecto. Falta PAD real y calibración. |
| BIO-04 | Alta | `matcher.identify` compara solo segundo descriptor; dos plantillas del mismo usuario podían ocultar un competidor muy cercano. | Corregido: mejor competidor de otra identidad, independientemente de duplicados. |
| BIO-05 | Alta | Vectores JSON no finitos, nulos, dimensiones inválidas o galerías corruptas podían causar errores o comparaciones no fiables. | Corregido en matcher, parse_vector_text y normalización semántica; datos incompatibles se omiten. |
| BIO-06 | Crítica | `face_api_bridge.extract` no cotejaba ID de respuesta; un timeout podía dejar respuesta del rostro anterior en stdout. | Corregido: correlación estricta, destrucción del worker ante desalineación/cancelación/timeout. Validar con Node y modelos verdaderos. |
| BIO-07 | Alta | Frames viejos de cámara quedaban en buffer tras caída; falta comprobación reciente de rostro. | Corregido: invalidación del buffer y filtro de antigüedad. Limitación: no garantiza identidad continua durante turnos largos. |
| COG-01 | Crítica | `bridge.resolve_context` permitía bio_summary y facts a KNOWN; no validaba expiración de sesión recibida directamente. | Corregido: KNOWN solo tono/detalle; autenticado vigente para biografía, hechos y recuerdos; revalidación tras espera remota. |
| COG-02 | Alta | Perfil cognitivo se cargaba principalmente cuando se delegaba a Odonato, no en la conversación local normal. | Integrado al snapshot periódico. Si lectura de perfil falla, se desactiva guardado automático local; se conserva contexto previo básico. Consulta SQL requiere validar contra Odonato existente. |
| COG-03 | Alta | `recall` selección en RAM con edad y revocación insuficientes; un perfil devuelto para otro usuario podía contaminar caché. | Corregido: dueño, TTL, autorización y filtro user_id; perfil ajeno ignorado. |
| COG-04 | Alta | Consulta pendiente a Odonato podía iniciar búsqueda semántica aun antes de aceptar la delegación, incluyendo respuesta negativa. | Corregido: uso remoto solo al pedirlo explícitamente o confirmar. |
| COG-05 | Media | Búsqueda local sin coincidencia devolvía recuerdos recientes irrelevantes. | Corregido para términos sin coincidencia: lista vacía. Mejoras futuras: búsqueda híbrida semántica/lexical y ranking reproducible. |
| COG-06 | Alta | No se descartaban recuerdos remotos vencidos al recuperar contexto. | Corregido: filtro de metadata expires_at en cliente; legado sin fecha se conserva. Para eliminar el dato remoto se requiere política de retención en Odonato. |
| DB-01 | Crítica | Snapshot incremental no eliminaba plantillas faciales retiradas mientras usuario seguía activo. | Corregido: replace autoritativo de galería, en una transacción con usuarios/perfiles. |
| DB-02 | Alta | `record_local_memory_with_outbox` prometía atomicidad, pero compartía conexión y otras corrutinas podían confirmar entre los INSERT. | Corregido: decorador cache_operation, exclusión mutua por tarea, BEGIN IMMEDIATE, commit/rollback; prueba de trigger de fallo y 20 escrituras concurrentes. |
| DB-03 | Alta | Recuerdo vencido o de usuario eliminado podía permanecer pendiente en outbox, reteniendo o enviando el texto. | Corregido: purga de evento asociado, cancelación por revocación y consentimiento; flush serializado. |
| DB-04 | Crítica | Consentimiento automático podía perder vigencia entre caché, embedding e INSERT remoto. | Mitigado: validación local y remota, consentimiento y estado en INSERT condicional; no toca esquema. Hace falta probar carreras de revocación contra PostgreSQL real y definir eliminación remota. |
| DB-05 | Alta | Reuso de ID estable de recuerdo por diferente persona; posibilidad de colisión lógica en persistencia. | Corregido: conflicto explícito de dueño/contenido y protección de ON CONFLICT. |
| DB-06 | Alta | SQLite local contenía datos sensibles sin permisos declarados; consultas sin índices de acceso frecuente. | Mitigado: modo 0600, UMask systemd 0077, cuatro índices locales; cifrado de disco/backup y rotación pendientes. |
| DB-07 | Media | Error al leer tabla de recordatorios se representaba como [] indistinguible de «sin recordatorios». | Corregido: None para lectura no disponible, [] autoritativo para borrar/desactivar. |
| REM-01 | Alta | Snapshot vacío no retiraba recordatorios revocados; hora errónea podía interrumpir la lista. | Corregido: replace autoritativo, horario validado, vigencia de usuario. |
| REM-02 | Alta | Reintentos de entrega acumulados podían bloquear recordatorios los días siguientes. | Corregido: last_attempt_date con reset diario; migración aditiva. |
| REM-03 | Alta | El TTS podía agotar todos los dispositivos sin error y aun así marcar recordatorio entregado; display podía reportar activo sin hardware. | Mitigado: fallos ALSA propagados, backend no disponible degradado y no marcar sin salida física si no hay voz. No equivale a confirmación humana, y una interrupción de TTS debe ensayarse en hardware. |
| REM-04 | Alta | AlertEscalationService existe, pero no está cableado como flujo de emergencia real en el daemon ni hay confirmación de envío al contacto. | Pendiente: protocolo de bienestar, gestión de contactos, canal autenticado, acuse, auditoría e intervención humana; no presentar como teleasistencia vital. |
| CORE-01 | Alta | `events._drop_one_low_priority_or_fail` olvidaba task_done al descartar y causaba timeout en join. | Corregido: contabilidad de cola balanceada. |
| CORE-02 | Alta | Cancelación de coroutine no esperada, arranque parcial de supervisor sin rollback, recursos del daemon creados antes del try/finally. | Corregido/mitigado: rollback y gather, AsyncExitStack, seguimiento de warmup, cierre de tareas y servidor HTTP; integración total aún por ensayar. |
| CORE-03 | Alta | Tareas/records remotos y tareas de coordinador podían acumularse o quedar vivos tras stop. | Corregido: registros limitados, done callback, cancelación esperada, ámbito de tareas de coordinador y rechazo de turnos de voz simultáneos. |
| NET-01 | Alta | HTTP sin token fuera de loopback fallaba después de inicializar recursos; comparación de token no-ASCII podía elevar excepción. | Corregido: validar antes de arrancar, comparación bytes, rechazar texto vacío. TLS, rate limiting y credenciales separadas siguen pendientes. |
| NET-02 | Alta | Consulta remota de invitado HTTP podía ir a canal físico de invitados o quedar inaccesible. | Corregido: transporte guest separado, espera del resultado por HTTP; no se comparte identidad física. |
| NET-03 | Media | HTTPX heredaba proxy ambiental de máquina para servicios LAN privados. | Corregido: trust_env=False en clientes locales, evitando exponer tráfico al proxy por defecto. Si la instalación depende de proxy deliberado, adaptar explícitamente. |
| HW-01 | Alta | GStreamer reiniciaba contador de fallos al iniciar proceso, antes de capturar un frame, reduciendo posibilidad de fallback; stderr sin consumidor podía saturarse. | Corregido: contador tras frame, vaciado del buffer, stderr no bloqueante, escalado fuera del loop. |
| HW-02 | Media | Parámetros de configuración NPU admitían tamaños diferentes de los que aceptaba RetinaFace 320 y vector remoto 1536. | Corregido: dimensiones fijas del contrato actual; el umbral facial y longitud de historial se conectan al runtime. |
| HW-03 | Alta | RKLLM vía ctypes no sujetaba completamente el recurso durante cancelación del hilo; ABI manual y posible bloqueo nativo. | Mitigado: shield/espera del hilo y lock antes de destruir; se necesita proceso aislado con timeout/recuperación y verificar ABI en Radxa. |
| VOZ-01 | Alta | Silero ONNX leía stdout sin deadline y bloqueaba el event loop. | Mitigado: lectura con select y límite, worker destruido en fallo, evaluación offload a hilo y respaldo EnergyVAD. Verificar latencia en ARM64. |
| VOZ-02 | Media | Wake regex podía interpretar prefijo robot de palabra más larga; tiempo de silencio asumía chunks 30ms. | Corregido: límite de palabra y duración PCM real. Deben calibrarse falsas activaciones y eco acústico. |
| VOZ-03 | Alta | STT/TTS por procesos podía quedar desalineado, sobrevivir cancelaciones o saturar stderr; Piper aceptaba longitud PCM arbitraria y CLI no aplicaba el texto sanitizado. | Mitigado: deadlines, tamaño PCM acotado, cierre de workers, sanitización compartida, kill/wait en cancelación/timeout. |
| VOZ-04 | Media | Texto de conversaciones y nombre fijo en logs/frases precargadas, Bluetooth MAC personal fija. | Mitigado: retirar trazas STT crudas y nombre fijo, MAC/nombre configurables; falta revisión de retención de logs y datos sensibles en errores. |
| DEV-01 | Media | pyproject declaraba solo tres dependencias a pesar de diversos imports, y versión desactualizada. | Corregido: dependencias coherentes con requirements, build-system, package-data JS y versión de distribución 2.0.2; API conserva 2.0.0 por compatibilidad. |
| DEV-02 | Media | ZIP incluía venv con binarios ARM y pyc; README refería fase 1 a pesar de más módulos. | Corregido: entrega portable, nuevas instrucciones, modo smoke, cambios y pruebas. |
| DEV-03 | Media | Fixtures usaban timestamps flotantes para expires_at o fechas fijas vencidas; primer frame y cámara desconectada se esperaban válidos. | Corregido: fixtures válidos y expectativas de seguridad coherentes; se preservan escenarios originales, se añaden regresiones. |

## 4. Riesgos pendientes antes de usar con un adulto mayor

- **Autenticación real:** PAD/desafío activo o segundo factor accesible, calibración de FAR/FRR con consentimiento, verificación robusta de presencia en cada acción sensible, renovación limitada. El modo experimental pasivo no es suficiente para producción.
- **Identidad de voz:** el reconocimiento facial no identifica automáticamente quién habló. Debe integrarse detección de interlocutor o confirmación explícita; no inferir consentimiento de cualquier voz presente. Durante turnos largos puede cambiar la persona. Aplicar control de entrega por sesión y presencia, y borrar estados invitados al cambiar de interlocutor.
- **Emergencias:** alertas actuales son eventos/auditoría, no canal de emergencia verificado; no hay sensor de caídas validado, ni transporte de notificación real, contacto confirmado, ni supervisión clínica. Mantener acompañamiento humano.
- **Recordatorios:** emisión de audio/pantalla no demuestra que el destinatario escuchó, vio o tomó un medicamento. El aviso genérico que se emite sin identidad sigue el comportamiento original; se necesita estado separado emitido/confirmado/omitido y revisión del usuario. Validar zona horaria del sistema, medianoche y DST. El robot no cambia dosis.
- **Transporte:** aislar red, TLS hacia Odonato y enlace HTTP si sale de loopback, PostgreSQL con roles mínimos (SELECT y solo INSERT permitidos), credenciales rotables. No usar credencial administradora. La consulta de embeddings y las escrituras remotas se deben probar contra cuentas de ensayo; no se verificó esquema real.
- **Retención:** localización de datos sensibles en perfil, outbox, SQLite y logs; cifrado de disco/backup, políticas de borrado, redacción y auditoría. El archivo SQLite tiene permisos de propietario, no cifrado. Outbox soporta fallos y estados terminales pero no tiene política completa de retención ni recuperación automática de pending_remote_contract después de una actualización.
- **Operación offline:** revocaciones desde servidor no pueden conocerse durante desconexión; TTL configurable. Reconsiderar 24 horas por defecto de permisos offline según nivel de riesgo. Definir acciones permitidas y acceso a privados offline.
- **NPU:** medir consumo, temperatura, memoria, latencia p95/p99 y tasa de aciertos simultáneos. Los wrappers RKNN/RKLLM actuales no garantizan reparto óptimo ni control total de NPU; la recuperación por proceso aislado y scheduler con prioridades sigue pendiente.
- **Versiones y supply chain:** usar lockfile por arquitectura, instalación en limpio en ARM64, hash de modelos y binarios, inventario SBOM, verificación de vulnerabilidades con base actualizada, CI de pruebas y revisiones. Los rangos del proyecto original se conservaron; no se efectuó escaneo CVE online ni se certificaron sus versiones.
- **Configuración:** separar URLs y credenciales reales, perfiles de desarrollo/producción, eliminar dependencias de rutas /home/radxa/robot mediante deployment reproducible. Las dimensiones TFT fijas del driver deben permanecer 480x320 hasta validar otro tamaño.

## 5. Propuesta de evolución del aprendizaje de AKIS (no implementada)

El código ya permite almacenar un recuerdo tras consentimiento, recuperar perfil y usar memoria de corto plazo. El feedback existente de «sí/no, ¿está bien la respuesta?» solo orienta delegación remota, no aprende una política ni ajusta pesos.

| Fase | Objetivo | Entregable y criterio |
|---|---|---|
| A. Calidad base | Consolidar esta revisión y comprobar funcionalidades previas de la Radxa. | Pruebas en ARM64, perfiles Odonato y reinicio, rollback probado. |
| B. Feedback explícito | Capturar correcciones verificadas, preferencia de tono/longitud, utilidad de respuesta, contexto y consentimiento. | Eventos de aprendizaje auditables con usuario, sesión, acción y resultado; no guardar audio bruto ni datos innecesarios. |
| C. Adaptación cognitiva | Resolver preferencias con reglas y memoria estructurada, prioridad y vigencia; versión y reversión del perfil. | Sugerir cambios en Odonato sin DDL hasta acordar contrato; aprobación del usuario y análisis de aislamiento. |
| D. Bandit contextual | Seleccionar tono, longitud, modelo local/remoto, presentación. Aprendizaje offline primero y shadow mode. | Política versionada; recompensa explícita, registro de selección, métricas por usuario, rollback. No explorar decisiones médicas ni de seguridad. |
| E. Evaluación de RL | Solo si bandit y reglas no resuelven secuencias de decisión; simulador, dataset consentido y evaluación fuera de línea. | Comparar baseline, estabilidad y costo, revisión humana; no actualizar automáticamente pesos LLM en dispositivo. |
| F. Robótica última | ESP32-S3 N16R8 como controlador independiente y Radxa como cerebro cognitivo. | Contrato serial o red autenticada, watchdog, parada segura, prioridad manual, límites de fuerza/velocidad y test separado. No se implementa en esta revisión. |

## 6. Estrategia de NPU y rendimiento

Mantener RetinaFace RKNN para detección; descriptor compatible face-api 128D en CPU/WASM hasta validar equivalencia con el modelo entrenado. Whisper RKNN usa encoder NPU y decoder CPU/ONNX según disponibilidad; Piper y Silero funcionan con CPU. RKLLM NPU para modelo local con fallback a Ollama CPU, Odonato para embeddings semánticos y consultas extendidas. El número nominal de TOPS no determina directamente tokens por segundo ni latencia.

Propuesta: instrumentar un scheduler para NPU con prioridades voz/percepción y LLM; medir latencia, memoria/temperatura y disponibilidad en combinación; usar modelos cuantizados previamente validados, no forzar conversión biométrica si cambia el espacio vectorial. Correlacionar métricas con eventos, publicar diagnóstico de backend real tras una inferencia (no solo por presencia de archivos), aplicar control térmico y fallback de modo medible.

## 7. Plan de aceptación y operación

1. Desplegar en copia: backup consistente de SQLite, modelos, .env y código; ejecutar smoke y pruebas unitarias en venv nuevo.
2. Validar Odonato con cuenta de prueba: snapshot usuarios/plantillas/perfiles/recordatorios, revocación, consentimiento, rollback, UUID e inserción idempotente, caída/reconexión y vectores 128D/1536D.
3. Validar hardware: captura/fallback de cámaras, rostros múltiples/foto/pantalla, reconocimiento con distancias/luces, STT/español, ruido/eco/barge-in, pantalla y touch, Bluetooth, bloqueo y apagado.
4. Ensayo sostenido: 24–72h en configuración real; medir CPU/RAM/NPU, temperatura, latencia, uso de disco y crecimiento de outbox, reinicios y reconexiones. No aprobar por una prueba corta.
5. Antes de acompañamiento real, revisar el mecanismo de autenticación privada y el sistema de recordatorios/alertas con responsable humano. Aprobar, documentar y poder volver a la versión anterior.

## 8. Evidencia y límites

Consultar VALIDACION.md. Se ejecutaron tests locales y compilación estática; se inspeccionaron módulos, dependencias, contratos y pruebas. Los modelos no están presentes en el ZIP y la máquina de auditoría no es una Radxa ni tiene acceso a Odonato; las pruebas de hardware y DB real no se ejecutaron. No se modificó la base de datos externa. Se entregan cambios de software y recomendaciones verificables, no garantías de funcionamiento en hardware o de protección biométrica absoluta.
