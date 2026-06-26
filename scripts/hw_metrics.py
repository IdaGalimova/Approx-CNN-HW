"""hw_metrics.py — Unified hardware metrics CLI for the BEP framework.

Two subcommands
---------------
measure
    Run Yosys + OpenSTA for one or more multipliers and save results to CSV.

estimate
    Given a hardware-metrics CSV, a layer mask, and a model, compute
    operation-weighted network-level hardware metrics and save to CSV.

Examples
--------
Measure a set of multipliers:

    python scripts/hw_metrics.py measure \\
        mul8s_1L2H mul8s_1KVA mul8u_185Q \\
        --output csv/hardware_metrics_results.csv

Estimate network cost for a single run (CIFAR-10):

    python scripts/hw_metrics.py estimate \\
        --model resnet18_cifar10 \\
        --multiplier mul8s_1L2H \\
        --layer-mask 00000000001111111100 \\
        --hardware-csv csv/hardware_metrics_results.csv

Batch estimate from a runs CSV (Tiny ImageNet):

    python scripts/hw_metrics.py estimate \\
        --model resnet18_tinyimagenet \\
        --runs-csv csv/adapt_stage_runs_tinyimagenet.csv \\
        --hardware-csv csv/hardware_metrics_results.csv \\
        --output csv/adapt_stage_runs_tinyimagenet_with_hw_metrics.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import sys
from collections import OrderedDict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.hardware_metrics import measure_multiplier
from src.hardware_metrics.network import NetworkMetrics, estimate_network_metrics
from src.models.resnet18_cifar10 import CIFAR10_RESNET18_LAYER_OPS
from src.models.resnet18_tinyimagenet import TINYIMAGENET_RESNET18_LAYER_OPS

DEFAULT_REFERENCE_MULTIPLIER = "mul8s_1KV8"
DEFAULT_HW_CSV = REPO_ROOT / "csv" / "hardware_metrics_results.csv"
DEFAULT_MEASURE_OUTPUT = REPO_ROOT / "csv" / "hardware_metrics_results.csv"

MODELS: dict[str, OrderedDict[str, int]] = {
    "resnet18_cifar10": CIFAR10_RESNET18_LAYER_OPS,
    "resnet18_tinyimagenet": TINYIMAGENET_RESNET18_LAYER_OPS,
}

METRIC_FIELDS = ("area", "delay_ns", "total_power_mw")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hardware metrics CLI for the BEP approximate-computing framework.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_measure_parser(subparsers)
    _add_estimate_parser(subparsers)

    args = parser.parse_args()
    if args.command == "measure":
        cmd_measure(args)
    else:
        cmd_estimate(args)


# ---------------------------------------------------------------------------
# measure subcommand
# ---------------------------------------------------------------------------

def _add_measure_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "measure",
        help="Run Yosys + OpenSTA for one or more multipliers and save to CSV.",
    )
    p.add_argument(
        "multipliers",
        nargs="+",
        metavar="MULTIPLIER",
        help="One or more multiplier names from EvoApproxLib (e.g. mul8s_1L2H).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MEASURE_OUTPUT,
        help=f"CSV file to append results to (default: {DEFAULT_MEASURE_OUTPUT}).",
    )
    p.add_argument(
        "--clock-period-ns",
        type=float,
        default=2.0,
        help="Clock period in nanoseconds for OpenSTA (default: 2.0).",
    )
    p.add_argument(
        "--input-activity",
        type=float,
        default=0.10,
        help="Switching activity for power analysis (default: 0.10).",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "hardware_metrics",
        help="Directory for intermediate Yosys/OpenSTA files.",
    )
    p.add_argument(
        "--yosys-command",
        default="yosys",
        help="Yosys executable (default: yosys).",
    )
    p.add_argument(
        "--sta-command",
        default="sta",
        help="OpenSTA executable (default: sta).",
    )


def cmd_measure(args: argparse.Namespace) -> None:
    output: Path = args.output
    existing = _load_hw_csv(output) if output.exists() else {}

    results: list[dict[str, Any]] = []
    for mult in args.multipliers:
        print(f"Measuring {mult} …")
        try:
            hw = measure_multiplier(
                mult_name=mult,
                clock_period_ns=args.clock_period_ns,
                input_activity=args.input_activity,
                results_dir=args.results_dir,
                yosys_command=args.yosys_command,
                sta_command=args.sta_command,
            )
            row = {
                "multiplier": mult,
                "status": "ok",
                "area": hw.area,
                "delay_ns": hw.delay_ns,
                "total_power_mw": hw.power.total_power_mw,
                "internal_power_mw": hw.power.internal_power_mw,
                "switching_power_mw": hw.power.switching_power_mw,
                "leakage_power_mw": hw.power.leakage_power_mw,
                "clock_period_ns": hw.clock_period_ns,
                "input_activity": hw.input_activity,
            }
            print(
                f"  area={hw.area}  delay={hw.delay_ns} ns  "
                f"power={hw.power.total_power_mw} mW"
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            row = {"multiplier": mult, "status": "error", "error": str(exc)}

        existing[mult] = row
        results.append(row)

    _write_hw_csv(output, list(existing.values()))
    print(f"\nWrote {len(existing)} row(s) to {output}")


# ---------------------------------------------------------------------------
# estimate subcommand
# ---------------------------------------------------------------------------

def _add_estimate_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "estimate",
        help="Compute operation-weighted network-level hardware metrics from a mask.",
    )
    p.add_argument(
        "--model",
        choices=list(MODELS),
        required=True,
        help="Model/dataset combination that determines per-layer MAC counts.",
    )
    p.add_argument(
        "--hardware-csv",
        type=Path,
        default=DEFAULT_HW_CSV,
        help=f"CSV with per-multiplier metrics (default: {DEFAULT_HW_CSV}).",
    )
    p.add_argument(
        "--reference-multiplier",
        default=DEFAULT_REFERENCE_MULTIPLIER,
        help=f"Exact baseline multiplier (default: {DEFAULT_REFERENCE_MULTIPLIER}).",
    )

    # Single-run mode
    single = p.add_argument_group("single-run mode")
    single.add_argument("--multiplier", help="Approximate multiplier name.")
    single.add_argument(
        "--layer-mask",
        help=(
            "Binary string of 0/1 per conv layer, or a Python list literal. "
            "Scientific notation from CSV tools is accepted."
        ),
    )
    single.add_argument("--accuracy", type=float, help="Optional accuracy to include.")

    # Batch mode
    batch = p.add_argument_group("batch mode")
    batch.add_argument(
        "--runs-csv",
        type=Path,
        help="CSV with multiplier + layer_mask columns (one row per experiment run).",
    )
    batch.add_argument(
        "--output",
        type=Path,
        help="Where to write the joined output CSV.",
    )


def cmd_estimate(args: argparse.Namespace) -> None:
    layer_ops = MODELS[args.model]
    hw_metrics = _load_hw_csv(args.hardware_csv)

    ref = args.reference_multiplier
    if ref not in hw_metrics:
        raise SystemExit(
            f"Reference multiplier {ref!r} not found in {args.hardware_csv}."
        )

    reference_hw = _dict_to_hw(hw_metrics[ref])

    # Build input rows
    if args.runs_csv:
        input_rows = _read_csv(args.runs_csv)
    elif args.multiplier and args.layer_mask:
        input_rows = [
            {
                "multiplier": args.multiplier,
                "layer_mask": args.layer_mask,
                "accuracy": args.accuracy,
            }
        ]
    else:
        raise SystemExit(
            "Provide either --runs-csv or both --multiplier and --layer-mask."
        )

    output_rows: list[dict[str, Any]] = []
    for row in input_rows:
        mult = str(row.get("multiplier", "")).strip()
        if not mult:
            print(f"WARNING: skipping row with no multiplier: {row}")
            continue
        if mult not in hw_metrics:
            print(f"WARNING: {mult!r} not in hardware CSV — skipping.")
            continue

        mask = _normalize_mask(row["layer_mask"], len(layer_ops))
        approx_layers = _layers_from_mask(mask, layer_ops)

        # If the CSV also has approx_layer_names, use it as the source of truth
        if row.get("approx_layer_names"):
            logged = _parse_layer_names(row["approx_layer_names"])
            if logged and logged != approx_layers:
                import warnings
                warnings.warn(
                    f"layer_mask and approx_layer_names disagree for "
                    f"multiplier={mult}. Using approx_layer_names.",
                    stacklevel=2,
                )
                approx_layers = logged

        approx_hw = _dict_to_hw(hw_metrics[mult])
        result: NetworkMetrics = estimate_network_metrics(
            layer_ops=layer_ops,
            approx_layers=approx_layers,
            approx_hw=approx_hw,
            reference_hw=reference_hw,
        )

        output_rows.append({
            "multiplier": mult,
            "approx_layer_names": ";".join(approx_layers),
            "accuracy": row.get("accuracy", ""),
            "area": result.area,
            "area_saved_pct": result.area_saved_pct,
            "delay_ns": result.delay_ns,
            "delay_saved_pct": result.delay_saved_pct,
            "total_power_mw": result.total_power_mw,
            "power_saved_pct": result.power_saved_pct,
        })

    if args.output:
        _write_estimate_csv(args.output, output_rows)
        print(f"Wrote {len(output_rows)} row(s) to {args.output}")
    else:
        _print_estimate_rows(output_rows)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_hw_csv(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_csv(path)
    return {
        row["multiplier"]: row
        for row in rows
        if row.get("multiplier", "").strip()
    }


def _write_hw_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "multiplier", "status",
        "area", "delay_ns",
        "total_power_mw", "internal_power_mw", "switching_power_mw", "leakage_power_mw",
        "clock_period_ns", "input_activity",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_estimate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "multiplier", "approx_layer_names", "accuracy",
        "area", "area_saved_pct",
        "delay_ns", "delay_saved_pct",
        "total_power_mw", "power_saved_pct",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _print_estimate_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        print(
            "multiplier={multiplier}  accuracy={accuracy}"
            "  area={area:.3f}  area_saved={area_saved:.2f}%"
            "  delay={delay:.3f} ns  delay_saved={delay_saved:.2f}%"
            "  power={power:.6f} mW  power_saved={power_saved:.2f}%".format(
                multiplier=row["multiplier"],
                accuracy=row.get("accuracy") or "n/a",
                area=float(row["area"] or 0),
                area_saved=float(row["area_saved_pct"] or 0),
                delay=float(row["delay_ns"] or 0),
                delay_saved=float(row["delay_saved_pct"] or 0),
                power=float(row["total_power_mw"] or 0),
                power_saved=float(row["power_saved_pct"] or 0),
            )
        )


# ---------------------------------------------------------------------------
# Mask / layer helpers
# ---------------------------------------------------------------------------

def _normalize_mask(mask_value: Any, expected_length: int) -> str:
    """Parse a layer mask from multiple formats into a zero-padded binary string."""
    text = str(mask_value).strip()
    if not text:
        raise ValueError("layer_mask is empty")

    if text.startswith("["):
        values = ast.literal_eval(text)
        bits = "".join(str(int(v)) for v in values)
    elif set(text) <= {"0", "1"}:
        bits = text
    else:
        # Handle scientific notation produced by spreadsheet tools
        try:
            bits = format(int(Decimal(text)), "d")
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Unsupported layer_mask format: {text!r}") from exc

    if set(bits) - {"0", "1"}:
        raise ValueError(f"layer_mask must contain only 0/1 values: {text!r}")
    if len(bits) > expected_length:
        raise ValueError(
            f"layer_mask has {len(bits)} bits, expected at most {expected_length}: {text!r}"
        )
    return bits.zfill(expected_length)


def _layers_from_mask(mask: str, layer_ops: OrderedDict[str, int]) -> list[str]:
    return [
        name
        for name, bit in zip(layer_ops, mask, strict=True)
        if bit == "1"
    ]


def _parse_layer_names(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError(f"approx_layer_names must be a list: {text!r}")
    return [str(item) for item in parsed]


def _dict_to_hw(row: dict[str, Any]):  # type: ignore[return]
    """Convert a hardware CSV row dict to a minimal HardwareMetrics-like object."""
    # Import here to avoid circular issues at module level
    from src.hardware_metrics.metrics import HardwareMetrics
    from src.hardware_metrics.power import PowerMetrics

    def _f(key: str) -> float | None:
        val = row.get(key)
        if val is None or str(val).strip() == "":
            return None
        return float(val)

    return HardwareMetrics(
        multiplier=str(row.get("multiplier", "")),
        area=_f("area"),
        delay_ns=_f("delay_ns"),
        power=PowerMetrics(
            internal_power_w=_mw_to_w(_f("internal_power_mw")),
            switching_power_w=_mw_to_w(_f("switching_power_mw")),
            leakage_power_w=_mw_to_w(_f("leakage_power_mw")),
            total_power_w=_mw_to_w(_f("total_power_mw")),
        ),
        clock_period_ns=_f("clock_period_ns") or 2.0,
        input_activity=_f("input_activity") or 0.10,
        yosys_log=Path(""),
        opensta_log=Path(""),
        mapped_verilog=Path(""),
    )


def _mw_to_w(mw: float | None) -> float | None:
    return None if mw is None else mw / 1000.0


if __name__ == "__main__":
    main()
