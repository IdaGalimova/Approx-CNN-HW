import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class ResNet18DatasetInterface(ABC):
    """Common interface for dataset-specific ResNet-18 integrations."""

    dataset_name: str
    default_data_dir: str
    num_classes: int

    def resolve_data_dir(self, data_dir: str | Path | None = None) -> Path:
        return Path(data_dir or self.default_data_dir)

    def create_loader(
        self,
        dataset: Dataset,
        batch_size: int = 128,
        shuffle: bool = False,
        num_workers: int = 0,
        drop_last: bool = False,
        pin_memory: bool = False,
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last,
            pin_memory=pin_memory,
        )

    @abstractmethod
    def create_model(
        self,
        pretrained: bool = True,
        map_location: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> nn.Module:
        raise NotImplementedError

    @abstractmethod
    def create_test_loader(
        self,
        data_dir: str | Path | None = None,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        **kwargs: Any,
    ) -> DataLoader:
        raise NotImplementedError

    @abstractmethod
    def create_calibration_loader(
        self,
        data_dir: str | Path | None = None,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        subset_stride: int = 10,
        dataset_percentage: float | None = None,
        **kwargs: Any,
    ) -> DataLoader:
        raise NotImplementedError


def count_conv2d_layers(model: nn.Module) -> int:
    return sum(1 for module in model.modules() if isinstance(module, nn.Conv2d))


def select_dataset_percentage_indices(dataset_size: int, percentage: float) -> list[int]:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if percentage <= 0 or percentage > 100:
        raise ValueError("percentage must be in the range (0, 100]")

    sample_count = max(1, round(dataset_size * percentage / 100))
    if sample_count >= dataset_size:
        return list(range(dataset_size))

    step = dataset_size / sample_count
    return [int(index * step) for index in range(sample_count)]


def _select_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in ("state_dict", "model_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value

    return checkpoint


def clean_state_dict_prefixes(
    state_dict: dict[str, torch.Tensor],
    prefixes: tuple[str, ...] = ("module.", "model."),
) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key.removeprefix(prefix)
        cleaned[new_key] = value
    return cleaned


def load_checkpoint_state_dict_from_url(
    url: str,
    map_location: str | torch.device = "cpu",
    file_name: str | None = None,
    clean_prefixes: bool = True,
) -> dict[str, torch.Tensor]:
    checkpoint = torch.hub.load_state_dict_from_url(
        url,
        map_location=map_location,
        file_name=file_name,
    )
    state_dict = _select_state_dict(checkpoint)
    if clean_prefixes:
        return clean_state_dict_prefixes(state_dict)
    return state_dict


def evaluate_classifier(
    model: nn.Module,
    data_loader: DataLoader,
    device: str | torch.device = "cpu",
    max_batches: int | None = None,
) -> dict[str, float]:
    device = torch.device(device)
    model = model.to(device).eval()

    total = 0
    correct = 0
    batches_seen = 0
    start = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(data_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            batches_seen += 1

    accuracy = 100.0 * correct / total if total else 0.0
    return {
        "accuracy": accuracy,
        "correct": correct,
        "elapsed_sec": time.time() - start,
        "num_batches": batches_seen,
        "num_samples": total,
    }
