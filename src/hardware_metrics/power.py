from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PowerMetrics:
    internal_power_w: float | None = None
    switching_power_w: float | None = None
    leakage_power_w: float | None = None
    total_power_w: float | None = None

    @property
    def internal_power_mw(self) -> float | None:
        return _watts_to_milliwatts(self.internal_power_w)

    @property
    def switching_power_mw(self) -> float | None:
        return _watts_to_milliwatts(self.switching_power_w)

    @property
    def leakage_power_mw(self) -> float | None:
        return _watts_to_milliwatts(self.leakage_power_w)

    @property
    def total_power_mw(self) -> float | None:
        return _watts_to_milliwatts(self.total_power_w)


def _watts_to_milliwatts(value: float | None) -> float | None:
    return value * 1000 if value is not None else None


def parse_power(log: str) -> PowerMetrics:
    for line in log.splitlines():
        if line.strip().lower().startswith("total"):
            values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
            if len(values) >= 4:
                return PowerMetrics(
                    internal_power_w=float(values[0]),
                    switching_power_w=float(values[1]),
                    leakage_power_w=float(values[2]),
                    total_power_w=float(values[3]),
                )

    return PowerMetrics()
