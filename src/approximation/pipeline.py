import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.approximation.adapt_layers import replace_selected_layers_with_adapt
from src.approximation.selectors import LayerSelector
from src.hardware_metrics import get_multiplier_metrics
from src.models.resnet18_cifar10 import create_resnet18_cifar10
from src.models.resnet18_common import evaluate_classifier
from src.models.resnet18_tinyimagenet import create_resnet18_tinyimagenet
from src.multipliers.lut import DEFAULT_OUTPUT_DIR as DEFAULT_ADAPT_LUT_DIR
from src.multipliers.main import prepare_evoapprox_multiplier
from src.quantization.main import calibrate_model, quantize_conv_linear_modules


def load_baseline_model(
    model_name: str | None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load a pretrained baseline model by name.

    Supported names: ``"resnet18_cifar10"``, ``"resnet18_tinyimagenet"``.
    """
    if model_name == "resnet18_cifar10":
        return create_resnet18_cifar10(pretrained=True, map_location=device)

    if model_name in {"resnet18_tinyimagenet", "resnet18_tiny_imagenet"}:
        return create_resnet18_tinyimagenet(pretrained=True, map_location=device)

    raise ValueError(
        f"Unsupported model_name: {model_name!r}. "
        "Pass your own nn.Module via the model= parameter instead."
    )


def run_adapt_evaluation(
    multiplier: str,
    layer_selector: LayerSelector,
    calibration_loader: DataLoader,
    test_loader: DataLoader,
    model_name: str | None = None,
    model: nn.Module | None = None,
    device: str | torch.device = "cpu",
    calibration_batches: int | None = 6,
    calibration_method: str = "percentile",
    calibration_percentile: float = 99.99,
    max_eval_batches: int | None = None,
    prepare_multiplier: bool = True,
    multiplier_kwargs: dict[str, Any] | None = None,
    collect_hardware_metrics: bool = False,
    hardware_metrics_kwargs: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    if model is None and model_name is None:
        raise ValueError("Provide either model_name (str) or model (nn.Module).")
    if model is not None and model_name is not None:
        raise ValueError("Provide model_name or model, not both.")

    device = torch.device(device)
    multiplier_info = None
    hardware_metrics = None

    if model is not None:
        baseline_model = model.to(device).eval()
    else:
        baseline_model = load_baseline_model(model_name=model_name, device=device)
    baseline_results = evaluate_classifier(
        model=baseline_model,
        data_loader=test_loader,
        device=device,
        max_batches=max_eval_batches,
    )

    quantized_model = quantize_conv_linear_modules(copy.deepcopy(baseline_model))
    quantized_model.to(device).eval()
    calibration_stats = calibrate_model(
        model=quantized_model,
        data_loader=calibration_loader,
        num_batches=calibration_batches,
        device=device,
        method=calibration_method,
        percentile=calibration_percentile,
        show_progress=show_progress,
    )

    quantized_results = evaluate_classifier(
        model=quantized_model,
        data_loader=test_loader,
        device=device,
        max_batches=max_eval_batches,
    )

    if prepare_multiplier:
        kwargs = {"lut_output_dir": DEFAULT_ADAPT_LUT_DIR}
        kwargs.update(multiplier_kwargs or {})
        lut_output_dir = Path(kwargs["lut_output_dir"])
        kwargs["lut_output_dir"] = lut_output_dir
        header_path = lut_output_dir / f"{multiplier}.h"
        if header_path.exists():
            multiplier_info = {
                "mult_name": multiplier,
                "header_path": header_path,
                "prepared": False,
            }
        else:
            multiplier_info = prepare_evoapprox_multiplier(
                mult_name=multiplier,
                verbose=show_progress,
                **kwargs,
            )
            multiplier_info["prepared"] = True

    if collect_hardware_metrics:
        hardware_metrics = get_multiplier_metrics(
            multiplier,
            **(hardware_metrics_kwargs or {}),
        )

    approximate_model = copy.deepcopy(quantized_model)
    approximate_model, replacements = replace_selected_layers_with_adapt(
        model=approximate_model,
        multiplier=multiplier,
        layer_selector=layer_selector,
    )
    approximate_model.to(device).eval()

    approximate_results = evaluate_classifier(
        model=approximate_model,
        data_loader=test_loader,
        device=device,
        max_batches=max_eval_batches,
    )
    replacement_dicts = [replacement.__dict__ for replacement in replacements]

    return {
        "model_name": model_name or type(model).__name__,
        "multiplier": multiplier,
        "device": str(device),
        "baseline": baseline_results,
        "quantized": quantized_results,
        "approximate": approximate_results,
        "calibration": calibration_stats,
        "replacements": replacement_dicts,
        "approximation_active": bool(replacement_dicts)
        and all(
            item["activation_amax_set"] and item["weight_amax_set"]
            for item in replacement_dicts
        ),
        "multiplier_info": multiplier_info,
        "hardware_metrics": hardware_metrics,
        "models": {
            "baseline": baseline_model,
            "quantized": quantized_model,
            "approximate": approximate_model,
        },
    }
