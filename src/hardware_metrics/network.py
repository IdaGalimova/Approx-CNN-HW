"""Network-level hardware metric estimation for approximate computing.

Given per-multiplier hardware metrics (from ``measure_multiplier``) and an
approximation configuration (which conv layers use the approximate multiplier),
this module estimates aggregate area, delay, and power for the whole network
using operation-count weighting:

    network_metric = exact_ops * ref_metric + approx_ops * approx_metric

Savings are relative to the all-exact baseline (reference multiplier on every
layer):

    baseline_metric = total_ops * ref_metric
    saved_pct       = (baseline - network_metric) / baseline * 100

Typical usage
-------------
    from src.hardware_metrics import measure_multiplier
    from src.hardware_metrics.network import estimate_network_metrics
    from src.models.resnet18_cifar10 import CIFAR10_RESNET18_LAYER_OPS

    approx_hw = measure_multiplier("mul8s_1L2H")
    ref_hw    = measure_multiplier("mul8s_1KV8")

    result = estimate_network_metrics(
        layer_ops     = CIFAR10_RESNET18_LAYER_OPS,
        approx_layers = ["layer3.0.conv1", "layer3.0.conv2"],
        approx_hw     = approx_hw,
        reference_hw  = ref_hw,
    )
    print(result.area_saved_pct)
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from .metrics import HardwareMetrics


@dataclass(frozen=True)
class NetworkMetrics:
    """Operation-weighted hardware cost estimate for a network configuration."""

    multiplier: str
    approx_layers: tuple[str, ...]
    total_ops: int
    approx_ops: int

    # Absolute values — same units as HardwareMetrics, scaled by op counts
    area: float | None
    delay_ns: float | None
    total_power_mw: float | None

    # Savings relative to the reference-multiplier-everywhere baseline
    area_saved_pct: float | None
    delay_saved_pct: float | None
    power_saved_pct: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "multiplier": self.multiplier,
            "approx_layers": list(self.approx_layers),
            "total_ops": self.total_ops,
            "approx_ops": self.approx_ops,
            "area": self.area,
            "area_saved_pct": self.area_saved_pct,
            "delay_ns": self.delay_ns,
            "delay_saved_pct": self.delay_saved_pct,
            "total_power_mw": self.total_power_mw,
            "power_saved_pct": self.power_saved_pct,
        }


def estimate_network_metrics(
    layer_ops: dict[str, int],
    approx_layers: Collection[str],
    approx_hw: HardwareMetrics,
    reference_hw: HardwareMetrics,
) -> NetworkMetrics:
    """Estimate network-level hardware metrics for an approximation configuration.

    Args:
        layer_ops:     Ordered mapping of conv layer name → MAC count.
                       Use the ``*_LAYER_OPS`` constants from ``src.models``.
        approx_layers: Names of layers replaced with the approximate multiplier.
                       All others use the reference multiplier.
        approx_hw:     Hardware metrics for the approximate multiplier.
        reference_hw:  Hardware metrics for the exact (reference) multiplier.

    Returns:
        :class:`NetworkMetrics` with operation-weighted area, delay, and power,
        plus percentage savings relative to using the reference multiplier on
        every layer.

    Raises:
        ValueError: If any name in *approx_layers* is not a key in *layer_ops*.
    """
    approx_set = set(approx_layers)
    unknown = approx_set - set(layer_ops)
    if unknown:
        raise ValueError(f"Unknown layer names (not in layer_ops): {sorted(unknown)}")

    total_ops = sum(layer_ops.values())
    approx_ops = sum(ops for name, ops in layer_ops.items() if name in approx_set)
    exact_ops = total_ops - approx_ops

    area = _weighted(reference_hw.area, approx_hw.area, exact_ops, approx_ops)
    delay_ns = _weighted(reference_hw.delay_ns, approx_hw.delay_ns, exact_ops, approx_ops)
    total_power_mw = _weighted(
        reference_hw.power.total_power_mw,
        approx_hw.power.total_power_mw,
        exact_ops,
        approx_ops,
    )

    baseline_area = _baseline(reference_hw.area, total_ops)
    baseline_delay = _baseline(reference_hw.delay_ns, total_ops)
    baseline_power = _baseline(reference_hw.power.total_power_mw, total_ops)

    return NetworkMetrics(
        multiplier=approx_hw.multiplier,
        approx_layers=tuple(sorted(approx_set)),
        total_ops=total_ops,
        approx_ops=approx_ops,
        area=area,
        delay_ns=delay_ns,
        total_power_mw=total_power_mw,
        area_saved_pct=_savings_pct(baseline_area, area),
        delay_saved_pct=_savings_pct(baseline_delay, delay_ns),
        power_saved_pct=_savings_pct(baseline_power, total_power_mw),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _weighted(
    ref: float | None,
    approx: float | None,
    exact_ops: int,
    approx_ops: int,
) -> float | None:
    """Return exact_ops * ref + approx_ops * approx, or None if either is None."""
    if ref is None or approx is None:
        return None
    return exact_ops * ref + approx_ops * approx


def _baseline(ref: float | None, total_ops: int) -> float | None:
    """Return total_ops * ref (the all-exact baseline), or None."""
    return None if ref is None else total_ops * ref


def _savings_pct(baseline: float | None, value: float | None) -> float | None:
    """Return (baseline - value) / baseline * 100, rounded to 4 dp, or None."""
    if baseline is None or baseline == 0 or value is None:
        return None
    return round(100.0 * (baseline - value) / baseline, 4)
