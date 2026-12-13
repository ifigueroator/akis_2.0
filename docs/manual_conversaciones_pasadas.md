# Manual de Consulta de Conversaciones Pasadas — AKIS 2.0

## 1. Arquitectura y lógica de implementación

### Registro local de conversaciones
- Cada turno sustantivo respondido localmente se resume automáticamente (`topic` + `summary`) y se persiste en `akis_cache.db` (tabla `robot_memories`) asociado al `person_id` reconocido (`KNOWN` o `AUTHENTICATED`), respetando `is_learning_paused`.
- También se encola en `LocalOutboxQueue` para sincronizarse con Odonato cuando haya red, sin perder datos offline.
- Si el usuario dice *"Robot, recuerda que..."*, el dato se guarda al instante con `kind="fact"`.

### Búsqueda por fecha, tema y persona
- `AkisCacheDB.search_memories_by_range` filtra por `user_id` (aislamiento estricto entre usuarios), rango temporal (`hoy`, `ayer`, `anteayer`, `esta semana`, `últimos 30 días`) y palabras clave del tema.
- Ordena de más reciente a más antigua y limita a un máximo de 5 opciones para mantener una respuesta cómoda por voz.

### Estado de "selección pendiente" con timeout y resumen hablado
- `ConversationRecallManager` ([recall.py](file:///home/ivan/Documentos/akis-2.0/src/cognitive/recall.py)) mantiene `pending_options` con un TTL de `45 s`.
- Cuando hay 2 a 5 coincidencias, AKIS lee una lista numerada corta sin IDs ni metadatos técnicos y espera la elección del usuario.
- Acepta selección ordinal (*"la primera"*, *"la segunda opción"*, *"la última"*), coincidencia por tema (*"lo del médico"*) o cancelación (*"ninguna"*, *"olvídalo"*). Si expira el timeout o el usuario cambia de tema, limpia el estado y responde la nueva consulta.

---

## 2. Flujo de diálogo y ejemplos reales

### A. Consulta por día y selección ordinal
- **Usuario:** *"Robot, ¿de qué hablamos ayer?"*
- **AKIS:** *"Encontré 2 temas de ayer: uno, cita con el médico; y dos, diferencia entre Wi-Fi y Ethernet. ¿Cuál quieres escuchar?"*
- **Usuario:** *"La primera."*
- **AKIS:** *"Sobre cita con el médico: Tienes control el viernes a las diez de la mañana."*

### B. Selección por tema
- **Usuario:** *"Robot, ¿te acuerdas de qué hablamos la última vez?"*
- **AKIS:** *"Encontré 3 temas de recientemente: uno, receta de sopa; dos, cita con el médico; y tres, qué es el H2O. ¿Cuál quieres escuchar?"*
- **Usuario:** *"Lo del médico."*
- **AKIS:** *"Sobre cita con el médico: Tienes control el viernes a las diez de la mañana."*

### C. Sin resultados en el día pedido
- **Usuario:** *"Robot, ¿qué hablamos anteayer?"*
- **AKIS:** *"No tengo conversaciones guardadas de anteayer. ¿Quieres que busque en los últimos días?"*
- **Usuario:** *"Sí."* → Lista las conversaciones recientes de los últimos 30 días.

### D. Cancelación
- **Usuario:** *"Ninguna, olvídalo."*
- **AKIS:** *"De acuerdo, dejamos el historial ahí."*

---

## 3. Manual de usuario (guía rápida por voz)

### Preguntar por charlas anteriores
- *"Robot, ¿de qué hablamos ayer?"*
- *"Robot, ¿te acuerdas de qué hablamos por última vez?"*
- *"Robot, ¿qué hablamos hoy?"*
- *"Robot, ¿te acuerdas cuando hablamos del médico?"*

### Guardar algo explícitamente
- *"Robot, recuerda que mañana debo tomar la pastilla a las nueve."*
- *"Robot, anota que las llaves están en el cajón azul."*

### Elegir de la lista o cancelar
- Por número: *"La primera"*, *"La segunda opción"*, *"La última"*.
- Por tema: *"Lo del médico"*, *"Lo de Wi-Fi"*.
- Para salir: *"Ninguna"*, *"Olvídalo"*, *"Cancelar"*.

