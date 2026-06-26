from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from pytorch_quantization import calib
from pytorch_quantization import nn as quant_nn
from pytorch_quantization.tensor_quant import QuantDescriptor


def create_adapt_quant_descriptor(
    num_bits: int = 8,
    calib_method: str = "histogram",
) -> QuantDescriptor:
    return QuantDescriptor(
        num_bits=num_bits,
        axis=None,
        calib_method=calib_method,
    )


def quantize_conv_linear_modules(
    module: nn.Module,
    quant_desc_input: QuantDescriptor | None = None,
    quant_desc_weight: QuantDescriptor | None = None,
) -> nn.Module:
    if quant_desc_input is None:
        quant_desc_input = create_adapt_quant_descriptor()
    if quant_desc_weight is None:
        quant_desc_weight = create_adapt_quant_descriptor()

    for name, child in list(module.named_children()):
        if isinstance(child, (quant_nn.Conv2d, quant_nn.Linear)):
            continue

        if isinstance(child, nn.Conv2d):
            new_layer = quant_nn.Conv2d(
                child.in_channels,
                child.out_channels,
                child.kernel_size,
                child.stride,
                child.padding,
                child.dilation,
                child.groups,
                child.bias is not None,
                quant_desc_input=quant_desc_input,
                quant_desc_weight=quant_desc_weight,
            )
            with torch.no_grad():
                new_layer.weight.copy_(child.weight)
                if child.bias is not None:
                    new_layer.bias.copy_(child.bias)
            setattr(module, name, new_layer)
        elif isinstance(child, nn.Linear):
            new_layer = quant_nn.Linear(
                child.in_features,
                child.out_features,
                child.bias is not None,
                quant_desc_input=quant_desc_input,
                quant_desc_weight=quant_desc_weight,
            )
            with torch.no_grad():
                new_layer.weight.copy_(child.weight)
                if child.bias is not None:
                    new_layer.bias.copy_(child.bias)
            setattr(module, name, new_layer)
        else:
            quantize_conv_linear_modules(
                child,
                quant_desc_input=quant_desc_input,
                quant_desc_weight=quant_desc_weight,
            )

    return module


def list_quantizers(model: nn.Module) -> list[tuple[str, quant_nn.TensorQuantizer]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, quant_nn.TensorQuantizer)
    ]


def collect_stats(
    model: nn.Module,
    data_loader: DataLoader,
    num_batches: int | None = 2,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> int:
    device = torch.device(device)
    model.to(device).eval()

    for _, module in list_quantizers(model):
        if module._calibrator is not None:
            module.disable_quant()
            module.enable_calib()
        else:
            module.disable()

    batches_seen = 0
    iterator = enumerate(data_loader)
    if show_progress:
        progress_total = num_batches if num_batches is not None else len(data_loader)
        iterator = tqdm(iterator, total=progress_total, desc="Calibrating")

    with torch.no_grad():
        for batch_idx, (images, _) in iterator:
            if num_batches is not None and batch_idx >= num_batches:
                break

            model(images.to(device))
            batches_seen += 1

    for _, module in list_quantizers(model):
        if module._calibrator is not None:
            module.enable_quant()
            module.disable_calib()
        else:
            module.enable()

    return batches_seen


def compute_amax(
    model: nn.Module,
    method: str = "percentile",
    percentile: float = 99.99,
    on_quantizer: Callable[[str, quant_nn.TensorQuantizer], None] | None = None,
) -> list[tuple[str, quant_nn.TensorQuantizer]]:
    calibrated_quantizers = []

    for name, module in list_quantizers(model):
        if module._calibrator is None:
            continue

        if isinstance(module._calibrator, calib.MaxCalibrator):
            module.load_calib_amax()
        else:
            module.load_calib_amax(method=method, percentile=percentile)

        calibrated_quantizers.append((name, module))
        if on_quantizer is not None:
            on_quantizer(name, module)

    return calibrated_quantizers


def calibrate_model(
    model: nn.Module,
    data_loader: DataLoader,
    num_batches: int | None = 6,
    device: str | torch.device = "cpu",
    method: str = "percentile",
    percentile: float = 99.99,
    show_progress: bool = True,
    verbose: bool = False,
) -> dict[str, int]:
    batches_seen = collect_stats(
        model=model,
        data_loader=data_loader,
        num_batches=num_batches,
        device=device,
        show_progress=show_progress,
    )

    on_quantizer = None
    if verbose:
        on_quantizer = lambda name, module: print(f"{name:50s} -> {module}")

    calibrated_quantizers = compute_amax(
        model=model,
        method=method,
        percentile=percentile,
        on_quantizer=on_quantizer,
    )

    return {
        "batches_seen": batches_seen,
        "num_quantizers": len(list_quantizers(model)),
        "num_calibrated_quantizers": len(calibrated_quantizers),
    }
