from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import CIFAR10

from src.models.resnet18_common import (
    ResNet18DatasetInterface,
    load_checkpoint_state_dict_from_url,
    select_dataset_percentage_indices,
)


# MAC counts per Conv2d layer for ResNet-18 on CIFAR-10 (32×32 input).
# Used for operation-weighted hardware metric estimation.
CIFAR10_RESNET18_LAYER_OPS: OrderedDict[str, int] = OrderedDict([
    ("conv1",                  1_769_472),
    ("layer1.0.conv1",        37_748_736),
    ("layer1.0.conv2",        37_748_736),
    ("layer1.1.conv1",        37_748_736),
    ("layer1.1.conv2",        37_748_736),
    ("layer2.0.conv1",        18_874_368),
    ("layer2.0.conv2",        37_748_736),
    ("layer2.0.downsample.0",  2_097_152),
    ("layer2.1.conv1",        37_748_736),
    ("layer2.1.conv2",        37_748_736),
    ("layer3.0.conv1",        18_874_368),
    ("layer3.0.conv2",        37_748_736),
    ("layer3.0.downsample.0",  2_097_152),
    ("layer3.1.conv1",        37_748_736),
    ("layer3.1.conv2",        37_748_736),
    ("layer4.0.conv1",        18_874_368),
    ("layer4.0.conv2",        37_748_736),
    ("layer4.0.downsample.0",  2_097_152),
    ("layer4.1.conv1",        37_748_736),
    ("layer4.1.conv2",        37_748_736),
])


CIFAR10_WEIGHTS_URL = (
    "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin"
)
DEFAULT_WEIGHTS_FILE = "resnet18_cifar10.pth"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


class Cifar10ResNet18(ResNet18DatasetInterface):
    dataset_name = "cifar10"
    default_data_dir = "datasets/cifar10_data"
    num_classes = 10

    def create_model(
        self,
        pretrained: bool = True,
        map_location: str | torch.device = "cpu",
        weights_file_name: str | None = DEFAULT_WEIGHTS_FILE,
        **_: Any,
    ) -> nn.Module:
        """Create a ResNet-18 adapted for CIFAR-10 (3×3 stem, no max-pool, 10-class head)."""
        model = timm.create_model("resnet18", pretrained=False, num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

        if pretrained:
            state_dict = load_checkpoint_state_dict_from_url(
                CIFAR10_WEIGHTS_URL,
                map_location=map_location,
                file_name=weights_file_name,
                clean_prefixes=False,
            )
            model.load_state_dict(state_dict)

        return model.eval()

    def test_transform(self) -> T.Compose:
        return T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            ]
        )

    def calibration_transform(self) -> T.Compose:
        return T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            ]
        )

    def create_test_loader(
        self,
        data_dir: str | Path | None = None,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        pin_memory: bool = False,
        **_: Any,
    ) -> DataLoader:
        dataset = CIFAR10(
            root=str(self.resolve_data_dir(data_dir)),
            train=False,
            download=download,
            transform=self.test_transform(),
        )
        return self.create_loader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=pin_memory,
        )

    def create_calibration_loader(
        self,
        data_dir: str | Path | None = None,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        subset_stride: int = 10,
        dataset_percentage: float | None = None,
        pin_memory: bool = False,
        **_: Any,
    ) -> DataLoader:
        dataset = CIFAR10(
            root=str(self.resolve_data_dir(data_dir)),
            train=True,
            download=download,
            transform=self.calibration_transform(),
        )
        if dataset_percentage is None:
            subset_indices = list(range(0, len(dataset), subset_stride))
        else:
            subset_indices = select_dataset_percentage_indices(
                dataset_size=len(dataset),
                percentage=dataset_percentage,
            )
        subset = torch.utils.data.Subset(dataset, subset_indices)

        return self.create_loader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=pin_memory,
        )


def create_resnet18_cifar10(
    pretrained: bool = True,
    map_location: str | torch.device = "cpu",
    weights_file_name: str | None = DEFAULT_WEIGHTS_FILE,
) -> nn.Module:
    return Cifar10ResNet18().create_model(
        pretrained=pretrained,
        map_location=map_location,
        weights_file_name=weights_file_name,
    )


def create_cifar10_test_loader(
    data_dir: str | Path = "datasets/cifar10_data",
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = True,
    pin_memory: bool = False,
) -> DataLoader:
    return Cifar10ResNet18().create_test_loader(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        download=download,
        pin_memory=pin_memory,
    )


def create_cifar10_calibration_loader(
    data_dir: str | Path = "datasets/cifar10_data",
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = True,
    subset_stride: int = 10,
    dataset_percentage: float | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    return Cifar10ResNet18().create_calibration_loader(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        download=download,
        subset_stride=subset_stride,
        dataset_percentage=dataset_percentage,
        pin_memory=pin_memory,
    )


def main() -> None:
    from src.models.resnet18_common import count_conv2d_layers

    model = create_resnet18_cifar10(pretrained=True)
    print("CIFAR-10 ResNet-18 loaded successfully")
    print(f"Conv2d layers: {count_conv2d_layers(model)}")


if __name__ == "__main__":
    main()
