from collections.abc import Callable, Iterable, Sequence

import torch.nn as nn

try:
    from pytorch_quantization import nn as quant_nn
except ImportError:
    quant_nn = None


LayerPredicate = Callable[[str, nn.Module, int], bool]
LayerSelector = Iterable[str] | Iterable[int] | LayerPredicate | None
StageSelector = int | str | Iterable[int | str]


def is_supported_approx_layer(module: nn.Module) -> bool:
    supported_types: tuple[type[nn.Module], ...] = (nn.Conv2d, nn.Linear)
    if quant_nn is not None:
        supported_types = supported_types + (quant_nn.Conv2d, quant_nn.Linear)

    return isinstance(module, supported_types)


def iter_supported_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if name and is_supported_approx_layer(module)
    ]


def get_supported_layer_names(model: nn.Module) -> list[str]:
    return [name for name, _ in iter_supported_layers(model)]


def get_conv_layer_names(model: nn.Module) -> list[str]:
    conv_types: tuple[type[nn.Module], ...] = (nn.Conv2d,)
    if quant_nn is not None:
        conv_types = conv_types + (quant_nn.Conv2d,)

    return [
        name
        for name, module in model.named_modules()
        if name and isinstance(module, conv_types)
    ]


def _normalize_stage_name(stage: int | str) -> str:
    if isinstance(stage, int):
        if stage < 1:
            raise ValueError("stage indices are 1-based and must be positive")
        return f"layer{stage}"

    stage_name = stage.strip()
    if stage_name.isdigit():
        return f"layer{stage_name}"
    if stage_name.startswith("layer") and stage_name[5:].isdigit():
        return stage_name

    raise ValueError(f"Unsupported stage selector: {stage!r}")


def _normalize_stage_selector(stages: StageSelector) -> list[str]:
    if isinstance(stages, int | str):
        return [_normalize_stage_name(stages)]

    return [_normalize_stage_name(stage) for stage in stages]


def get_stage_conv_layer_names(
    conv_layer_names: Sequence[str],
    stages: StageSelector,
    include_downsample: bool = False,
) -> list[str]:
    """Return conv layer names belonging to the given ResNet stages, excluding downsample by default."""
    stage_names = tuple(f"{stage}." for stage in _normalize_stage_selector(stages))

    return [
        name
        for name in conv_layer_names
        if name.startswith(stage_names)
        and (include_downsample or "downsample" not in name)
    ]


def make_stage_mask(
    conv_layer_names: Sequence[str],
    stages: StageSelector,
    include_downsample: bool = False,
) -> list[int]:
    selected_names = set(
        get_stage_conv_layer_names(
            conv_layer_names=conv_layer_names,
            stages=stages,
            include_downsample=include_downsample,
        )
    )
    return [1 if name in selected_names else 0 for name in conv_layer_names]


def resolve_layer_selector(
    model: nn.Module,
    layer_selector: LayerSelector = None,
) -> set[str]:
    layers = iter_supported_layers(model)

    if layer_selector is None:
        return {name for name, _ in layers}

    if callable(layer_selector):
        return {
            name
            for index, (name, module) in enumerate(layers)
            if layer_selector(name, module, index)
        }

    selected = list(layer_selector)
    if not selected:
        return set()

    if all(isinstance(item, str) for item in selected):
        available = {name for name, _ in layers}
        selected_names = set(selected)
        unknown = selected_names - available
        if unknown:
            formatted = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown layer name(s): {formatted}")
        return selected_names

    if all(isinstance(item, int) for item in selected):
        if len(selected) == len(layers) and set(selected).issubset({0, 1}):
            return {
                name
                for enabled, (name, _) in zip(selected, layers, strict=True)
                if enabled
            }

        selected_names = set()
        for index in selected:
            if index < 0 or index >= len(layers):
                raise ValueError(
                    f"Layer index {index} is out of range for {len(layers)} supported layers"
                )
            selected_names.add(layers[index][0])
        return selected_names

    raise TypeError(
        "layer_selector must be None, a callable, layer names, layer indices, or a 0/1 mask"
    )
