"""Lectura de telemetría térmica y memoria del sistema (Linux /sys y /proc)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


@dataclass(frozen=True)
class SystemTelemetry:
    temperatures_c: Dict[str, float]
    max_temp_c: float
    npu_temp_c: float
    mem_available_mb: float


class SystemTelemetryReader:
    """Lee sensores térmicos y RAM disponible sin dependencias externas."""

    def __init__(
        self,
        thermal_root: Path = Path("/sys/class/thermal"),
        meminfo_path: Path = Path("/proc/meminfo"),
    ) -> None:
        self.thermal_root = thermal_root
        self.meminfo_path = meminfo_path

    def read(self) -> SystemTelemetry:
        temps: Dict[str, float] = {}
        if self.thermal_root.exists():
            for zone in sorted(self.thermal_root.glob("thermal_zone*")):
                type_file = zone / "type"
                temp_file = zone / "temp"
                if type_file.exists() and temp_file.exists():
                    try:
                        z_name = type_file.read_text(encoding="utf-8").strip()
                        raw = int(temp_file.read_text(encoding="utf-8").strip())
                        temps[z_name] = round(raw / 1000.0, 2)
                    except Exception:
                        continue

        max_temp = max(temps.values()) if temps else 0.0
        npu_temp = temps.get("npu-thermal", max_temp)

        mem_avail_mb = 0.0
        if self.meminfo_path.exists():
            try:
                for line in self.meminfo_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        mem_avail_mb = round(kb / 1024.0, 1)
                        break
            except Exception:
                pass

        return SystemTelemetry(
            temperatures_c=temps,
            max_temp_c=max_temp,
            npu_temp_c=npu_temp,
            mem_available_mb=mem_avail_mb,
        )

