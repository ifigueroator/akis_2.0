# Pantalla TFT ILI9488 — Fase 10 (Radxa Rock 4D)

- **Controlador**: ILI9488 `480×320`, interfaz SPI (`/dev/spidev1.0`), formato **RGB666** (3 bytes/px con los 6 bits superiores por canal: `val & 0xFC`).
- **Accesibilidad**: alto contraste, tipografía grande (`34 / 22 / 16 px`), estado del robot claro y conectividad Odonato sin exponer datos privados.
- **No bloqueo**: `DisplayService.render()` ejecuta Pillow y la escritura SPI en `asyncio.to_thread` bajo `asyncio.Lock`.

