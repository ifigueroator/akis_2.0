# ADR-001: Arquitectura modular desde cero y dirección de dependencias

- **Estado**: Aceptado (Fase 1)
- **Contexto**: Los repositorios previos (`robot/` y `robot2.0/`) mezclaban lógica de hardware, Node/WASM y acceso directo a base de datos. AKIS 2.0 inicia desde cero para Radxa Rock 4D (`aarch64`).
- **Decisión**: Separar estrictamente `config/`, `src/core/` (infraestructura transversal) y `src/interfaces/` (contratos por dominio). Ningún módulo puede importar controladores de hardware de fases futuras ni generar dependencias circulares.
- **Consecuencias**: Cada fase posterior implementará una interfaz definida en `src/interfaces/`, permitiendo pruebas unitarias aisladas con mocks en PC (`x86_64`) antes de validar en la Radxa (`aarch64`).

