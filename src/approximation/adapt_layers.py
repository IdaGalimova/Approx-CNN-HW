import copy
from dataclasses import dataclass
import shutil
import sys

import torch
import torch.nn as nn

from adapt.approx_layers import axx_layers as approxNN

try:
    from pytorch_quantization import nn as quant_nn
except ImportError:
    quant_nn = None

from src.approximation.selectors import LayerSelector, resolve_layer_selector


@dataclass(frozen=True)
class ReplacementSummary:
    name: str
    original_type: str
    replacement_type: str
    multiplier: str
    activation_amax_set: bool
    weight_amax_set: bool


def ensure_adapt_build_environment() -> None:
    if sys.platform.startswith("win") and shutil.which("cl") is None:
        raise RuntimeError(
            "AdaPT needs to compile a PyTorch C++ extension, but MSVC 'cl.exe' "
            "is not available in this Python/Jupyter environment. Install Visual "
            "Studio Build Tools with the C++ workload, then launch Jupyter from "
            "an x64 Native Tools Command Prompt or Developer PowerShell so 'cl' "
            "is on PATH."
        )


def _first_existing_attr(module: nn.Module, attr_names: tuple[str, ...]):
    for attr_name in attr_names:
        if hasattr(module, attr_name):
            return getattr(module, attr_name)
    return None


def _copy_quantizer_amax(
    source: nn.Module,
    target: nn.Module,
    source_attr_names: tuple[str, ...],
    target_attr_name: str,
) -> None:
    source_quantizer = _first_existing_attr(source, source_attr_names)
    target_quantizer = getattr(target, target_attr_name, None)
    if source_quantizer is None or target_quantizer is None:
        return

    source_amax = getattr(source_quantizer, "amax", None)
    if source_amax is None:
        return

    target_quantizer._amax = source_amax.detach().clone()
    if hasattr(target_quantizer, "enable_quant"):
        target_quantizer.enable_quant()
    if hasattr(target_quantizer, "disable_calib"):
        target_quantizer.disable_calib()


def _has_amax(module: nn.Module, attr_name: str) -> bool:
    quantizer = getattr(module, attr_name, None)
    return quantizer is not None and getattr(quantizer, "amax", None) is not None


def _copy_common_state(source: nn.Module, target: nn.Module) -> None:
    with torch.no_grad():
        target.weight.copy_(source.weight)
        if source.bias is not None and target.bias is not None:
            target.bias.copy_(source.bias)

    _copy_quantizer_amax(
        source=source,
        target=target,
        source_attr_names=("quantizer", "input_quantizer", "_input_quantizer"),
        target_attr_name="quantizer",
    )
    _copy_quantizer_amax(
        source=source,
        target=target,
        source_attr_names=("quantizer_w", "weight_quantizer", "_weight_quantizer"),
        target_attr_name="quantizer_w",
    )

    target.training = source.training


def _adapt_conv2d(source: nn.Conv2d, multiplier: str) -> approxNN.AdaPT_Conv2d:
    target = approxNN.AdaPT_Conv2d(
        in_channels=source.in_channels,
        out_channels=source.out_channels,
        kernel_size=source.kernel_size,
        stride=source.stride,
        padding=source.padding,
        dilation=source.dilation,
        groups=source.groups,
        bias=source.bias is not None,
        padding_mode=source.padding_mode,
        axx_mult=multiplier,
    )
    _copy_common_state(source, target)
    return target


def _adapt_linear(source: nn.Linear, multiplier: str) -> approxNN.AdaPT_Linear:
    target = approxNN.AdaPT_Linear(
        size_in=source.in_features,
        size_out=source.out_features,
        bias=source.bias is not None,
        axx_mult=multiplier,
    )
    _copy_common_state(source, target)
    return target


def _replace_child(
    parent: nn.Module,
    child_name: str,
    child: nn.Module,
    multiplier: str,
) -> nn.Module:
    if isinstance(child, approxNN.AdaPT_Conv2d | approxNN.AdaPT_Linear):
        return child

    conv_types: tuple[type[nn.Module], ...] = (nn.Conv2d,)
    linear_types: tuple[type[nn.Module], ...] = (nn.Linear,)
    if quant_nn is not None:
        conv_types = conv_types + (quant_nn.Conv2d,)
        linear_types = linear_types + (quant_nn.Linear,)

    if isinstance(child, conv_types):
        return _adapt_conv2d(child, multiplier)

    if isinstance(child, linear_types):
        return _adapt_linear(child, multiplier)

    raise TypeError(
        f"Layer {child_name} has unsupported type {type(child).__name__}; "
        "only Conv2d and Linear are supported"
    )


def replace_selected_layers_with_adapt(
    model: nn.Module,
    multiplier: str,
    layer_selector: LayerSelector = None,
) -> tuple[nn.Module, list[ReplacementSummary]]:
    ensure_adapt_build_environment()

    selected_names = resolve_layer_selector(model, layer_selector)
    replacements: list[ReplacementSummary] = []

    def _replace(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            if full_name in selected_names:
                replacement = _replace_child(module, full_name, child, multiplier)
                setattr(module, name, replacement)
                replacements.append(
                    ReplacementSummary(
                        name=full_name,
                        original_type=type(child).__name__,
                        replacement_type=type(replacement).__name__,
                        multiplier=multiplier,
                        activation_amax_set=_has_amax(replacement, "quantizer"),
                        weight_amax_set=_has_amax(replacement, "quantizer_w"),
                    )
                )
            else:
                _replace(child, full_name)

    _replace(model)

    replaced_names = {replacement.name for replacement in replacements}
    missing = selected_names - replaced_names
    if missing:
        formatted = ", ".join(sorted(missing))
        raise ValueError(f"Selected layer(s) were not replaced: {formatted}")

    return model, replacements


def replace_selected_convs_with_adapt(
    model: nn.Module,
    layer_selector: LayerSelector,
    axx_mult: str,
) -> nn.Module:
    replaced_model, _ = replace_selected_layers_with_adapt(
        model=model,
        multiplier=axx_mult,
        layer_selector=layer_selector,
    )
    return replaced_model
