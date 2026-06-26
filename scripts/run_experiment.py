"""run_experiment.py — Run a single layer-wise approximation experiment.

Applies one approximate multiplier to selected conv layers of ResNet-18 and
reports baseline accuracy, quantised accuracy, and approximate accuracy.

Usage examples
--------------
# Approximate stages 3 and 4 with mul8s_1L2H on CIFAR-10:
    python scripts/run_experiment.py \\
        --model resnet18_cifar10 \\
        --multiplier mul8s_1L2H \\
        --stages 3 4

# Approximate all conv layers with mul8s_1KR6 on Tiny ImageNet:
    python scripts/run_experiment.py \\
        --model resnet18_tinyimagenet \\
        --multiplier mul8s_1KR6 \\
        --all-layers

# Approximate specific layers by name:
    python scripts/run_experiment.py \\
        --model resnet18_cifar10 \\
        --multiplier mul8s_1L2H \\
        --layers layer3.0.conv1 layer3.0.conv2 layer3.1.conv1 layer3.1.conv2

# Include network-level hardware metrics from a pre-measured CSV:
    python scripts/run_experiment.py \\
        --model resnet18_cifar10 \\
        --multiplier mul8s_1L2H \\
        --stages 3 4 \\
        --hardware-csv data/hardware_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.approximation.pipeline import run_adapt_evaluation
from src.approximation.selectors import get_stage_conv_layer_names, get_conv_layer_names
from src.hardware_metrics.network import estimate_network_metrics
from src.models.resnet18_cifar10 import Cifar10ResNet18, CIFAR10_RESNET18_LAYER_OPS
from src.models.resnet18_tinyimagenet import TinyImageNetResNet18, TINYIMAGENET_RESNET18_LAYER_OPS


MODEL_INTERFACES = {
    "resnet18_cifar10": Cifar10ResNet18,
    "resnet18_tinyimagenet": TinyImageNetResNet18,
}

MODEL_LAYER_OPS = {
    "resnet18_cifar10": CIFAR10_RESNET18_LAYER_OPS,
    "resnet18_tinyimagenet": TINYIMAGENET_RESNET18_LAYER_OPS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=list(MODEL_INTERFACES), required=True)
    parser.add_argument("--multiplier", required=True,
                        help="EvoApproxLib multiplier name, e.g. mul8s_1L2H")
    parser.add_argument("--reference-multiplier", default="mul8s_1KV8",
                        help="Exact baseline for hardware savings (default: mul8s_1KV8)")

    layer_group = parser.add_mutually_exclusive_group(required=True)
    layer_group.add_argument("--stages", nargs="+", type=int, metavar="STAGE",
                             help="ResNet stage numbers to approximate (1-4)")
    layer_group.add_argument("--all-layers", action="store_true",
                             help="Approximate all conv layers")
    layer_group.add_argument("--layers", nargs="+", metavar="LAYER",
                             help="Specific layer names to approximate")

    parser.add_argument("--hardware-csv", type=Path,
                        default=REPO_ROOT / "data" / "hardware_metrics.csv",
                        help="Pre-measured per-multiplier hardware metrics CSV")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-eval-batches", type=int, default=None,
                        help="Limit evaluation to N batches (useful for quick tests)")
    return parser.parse_args()


def _load_hw_csv(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["multiplier"]: row for row in csv.DictReader(f) if row.get("multiplier")}


def _row_to_hw(row: dict):
    from src.hardware_metrics.metrics import HardwareMetrics
    from src.hardware_metrics.power import PowerMetrics

    def f(k):
        return float(row[k]) if row.get(k, "").strip() else None

    return HardwareMetrics(
        multiplier=row["multiplier"],
        area=f("area"),
        delay_ns=f("delay_ns"),
        power=PowerMetrics(total_power_w=(f("total_power_mw") or 0.0) / 1000.0),
        clock_period_ns=2.0,
        input_activity=0.1,
        yosys_log=Path(""),
        opensta_log=Path(""),
        mapped_verilog=Path(""),
    )


def main() -> None:
    args = parse_args()

    # ── Build layer selector ──────────────────────────────────────────────
    interface = MODEL_INTERFACES[args.model]()
    model_tmp = interface.create_model(pretrained=False)
    conv_names = get_conv_layer_names(model_tmp)

    if args.all_layers:
        layer_selector = conv_names
    elif args.stages:
        layer_selector = get_stage_conv_layer_names(conv_names, stages=args.stages)
    else:
        layer_selector = args.layers

    print(f"\nModel     : {args.model}")
    print(f"Multiplier: {args.multiplier}")
    print(f"Layers    : {layer_selector}\n")

    # ── Create data loaders ───────────────────────────────────────────────
    calibration_loader = interface.create_calibration_loader(batch_size=args.batch_size)
    test_loader = interface.create_test_loader(batch_size=args.batch_size)

    # ── Run approximation ─────────────────────────────────────────────────
    results = run_adapt_evaluation(
        model_name=args.model,
        multiplier=args.multiplier,
        layer_selector=layer_selector,
        calibration_loader=calibration_loader,
        test_loader=test_loader,
        device=args.device,
        max_eval_batches=args.max_eval_batches,
        collect_hardware_metrics=False,
    )

    print(f"Baseline accuracy   : {results['baseline']['accuracy']:.2f}%")
    print(f"Quantised accuracy  : {results['quantized']['accuracy']:.2f}%")
    print(f"Approximate accuracy: {results['approximate']['accuracy']:.2f}%")

    # ── Network-level hardware metrics (if CSV available) ─────────────────
    hw_data = _load_hw_csv(args.hardware_csv)
    if args.multiplier in hw_data and args.reference_multiplier in hw_data:
        approx_layers = [r["name"] for r in results["replacements"]]
        layer_ops = MODEL_LAYER_OPS[args.model]
        net = estimate_network_metrics(
            layer_ops=layer_ops,
            approx_layers=approx_layers,
            approx_hw=_row_to_hw(hw_data[args.multiplier]),
            reference_hw=_row_to_hw(hw_data[args.reference_multiplier]),
        )
        print(f"\nNetwork-level hardware ({len(approx_layers)} approximated layers):")
        print(f"  Area saved  : {net.area_saved_pct:.2f}%")
        print(f"  Delay saved : {net.delay_saved_pct:.2f}%")
        print(f"  Power saved : {net.power_saved_pct:.2f}%")
    else:
        print(
            f"\n(Hardware metrics not available — run: "
            f"python scripts/hw_metrics.py measure {args.multiplier} {args.reference_multiplier})"
        )


if __name__ == "__main__":
    main()
