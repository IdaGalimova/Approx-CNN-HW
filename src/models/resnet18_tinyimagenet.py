from collections import OrderedDict
from pathlib import Path
import shutil
from typing import Any
import urllib.request
import zipfile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18 as torchvision_resnet18

from src.models.resnet18_common import (
    ResNet18DatasetInterface,
    load_checkpoint_state_dict_from_url,
    select_dataset_percentage_indices,
)


# MAC counts per Conv2d layer for ResNet-18 on Tiny ImageNet (64×64 input, resized to 224×224).
# Used for operation-weighted hardware metric estimation.
TINYIMAGENET_RESNET18_LAYER_OPS: OrderedDict[str, int] = OrderedDict([
    ("conv1",                  118_013_952),
    ("layer1.0.conv1",         115_605_504),
    ("layer1.0.conv2",         115_605_504),
    ("layer1.1.conv1",         115_605_504),
    ("layer1.1.conv2",         115_605_504),
    ("layer2.0.conv1",          57_802_752),
    ("layer2.0.conv2",         115_605_504),
    ("layer2.0.downsample.0",    6_422_528),
    ("layer2.1.conv1",         115_605_504),
    ("layer2.1.conv2",         115_605_504),
    ("layer3.0.conv1",          57_802_752),
    ("layer3.0.conv2",         115_605_504),
    ("layer3.0.downsample.0",    6_422_528),
    ("layer3.1.conv1",         115_605_504),
    ("layer3.1.conv2",         115_605_504),
    ("layer4.0.conv1",          57_802_752),
    ("layer4.0.conv2",         115_605_504),
    ("layer4.0.downsample.0",    6_422_528),
    ("layer4.1.conv1",         115_605_504),
    ("layer4.1.conv2",         115_605_504),
])


TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_IMAGENET_WEIGHTS_URL = (
    "https://huggingface.co/chinmay1510/resnet18-tinyimagenet-200"
    "/resolve/main/checkpoints/best.pt"
)
DEFAULT_TINY_IMAGENET_WEIGHTS_FILE = "resnet18_tinyimagenet_best.pt"
TINY_IMAGENET_MEAN = (0.485, 0.456, 0.406)
TINY_IMAGENET_STD = (0.229, 0.224, 0.225)


class TinyImageNetResNet18(ResNet18DatasetInterface):
    dataset_name = "tinyimagenet"
    default_data_dir = "datasets/tiny-imagenet-200"
    num_classes = 200

    def create_model(
        self,
        pretrained: bool = True,
        map_location: str | torch.device = "cpu",
        weights_file_name: str | None = DEFAULT_TINY_IMAGENET_WEIGHTS_FILE,
        strict: bool = False,
        **_: Any,
    ) -> nn.Module:
        """Create a standard ResNet-18 with a 200-class head for Tiny ImageNet."""
        model = torchvision_resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, self.num_classes)

        if pretrained:
            state_dict = load_checkpoint_state_dict_from_url(
                TINY_IMAGENET_WEIGHTS_URL,
                map_location=map_location,
                file_name=weights_file_name,
                clean_prefixes=True,
            )
            model.load_state_dict(state_dict, strict=strict)

        return model.eval()

    def eval_transform(self) -> T.Compose:
        return T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=TINY_IMAGENET_MEAN, std=TINY_IMAGENET_STD),
            ]
        )

    def train_transform(self) -> T.Compose:
        return T.Compose(
            [
                T.Resize((224, 224)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=TINY_IMAGENET_MEAN, std=TINY_IMAGENET_STD),
            ]
        )

    def download_dataset(
        self,
        data_dir: str | Path | None = None,
        archive_url: str = TINY_IMAGENET_URL,
    ) -> Path:
        data_dir = self.resolve_data_dir(data_dir)
        if data_dir.exists():
            return data_dir

        data_dir.parent.mkdir(parents=True, exist_ok=True)
        archive_path = data_dir.with_suffix(".zip")
        urllib.request.urlretrieve(archive_url, archive_path)

        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(data_dir.parent)

        if data_dir.exists():
            return data_dir

        extracted_dir = data_dir.parent / "tiny-imagenet-200"
        if extracted_dir.exists():
            return extracted_dir

        raise FileNotFoundError(f"Tiny ImageNet was not extracted to {data_dir}")

    def prepare_validation_dir(self, data_dir: str | Path | None = None) -> Path:
        data_dir = self.resolve_data_dir(data_dir)
        val_dir = data_dir / "val"
        val_images_dir = val_dir / "images"
        val_annotations = val_dir / "val_annotations.txt"

        if not val_dir.exists():
            raise FileNotFoundError(
                f"Tiny ImageNet validation directory not found: {val_dir}"
            )

        if not val_images_dir.exists():
            return val_dir

        if not val_annotations.exists():
            raise FileNotFoundError(
                f"Tiny ImageNet validation annotations not found: {val_annotations}"
            )

        with val_annotations.open("r", encoding="utf-8") as annotations:
            for line in annotations:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue

                image_name, class_name = parts[0], parts[1]
                class_dir = val_dir / class_name
                class_dir.mkdir(exist_ok=True)

                source = val_images_dir / image_name
                target = class_dir / image_name
                if source.exists():
                    shutil.move(str(source), str(target))

        shutil.rmtree(val_images_dir)
        return val_dir

    def ensure_dataset_ready(
        self,
        data_dir: str | Path | None = None,
        download: bool = True,
    ) -> Path:
        data_dir = self.resolve_data_dir(data_dir)
        if not data_dir.exists():
            if not download:
                raise FileNotFoundError(f"Tiny ImageNet directory not found: {data_dir}")
            data_dir = self.download_dataset(data_dir=data_dir)

        self.prepare_validation_dir(data_dir=data_dir)
        return data_dir

    def create_test_loader(
        self,
        data_dir: str | Path | None = None,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        subset_stride: int | None = None,
        dataset_percentage: float | None = None,
        pin_memory: bool = False,
        **_: Any,
    ) -> DataLoader:
        data_dir = self.ensure_dataset_ready(data_dir=data_dir, download=download)
        dataset = ImageFolder(
            root=str(data_dir / "val"),
            transform=self.eval_transform(),
        )
        if dataset_percentage is not None:
            subset_indices = select_dataset_percentage_indices(
                dataset_size=len(dataset),
                percentage=dataset_percentage,
            )
            dataset = torch.utils.data.Subset(dataset, subset_indices)
        elif subset_stride is not None:
            dataset = torch.utils.data.Subset(dataset, range(0, len(dataset), subset_stride))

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
        data_dir = self.ensure_dataset_ready(data_dir=data_dir, download=download)
        dataset = ImageFolder(
            root=str(data_dir / "train"),
            transform=self.train_transform(),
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


def create_resnet18_tinyimagenet(
    pretrained: bool = True,
    map_location: str | torch.device = "cpu",
    weights_file_name: str | None = DEFAULT_TINY_IMAGENET_WEIGHTS_FILE,
    strict: bool = False,
) -> nn.Module:
    return TinyImageNetResNet18().create_model(
        pretrained=pretrained,
        map_location=map_location,
        weights_file_name=weights_file_name,
        strict=strict,
    )


def download_tiny_imagenet(
    data_dir: str | Path = "datasets/tiny-imagenet-200",
    archive_url: str = TINY_IMAGENET_URL,
) -> Path:
    return TinyImageNetResNet18().download_dataset(
        data_dir=data_dir,
        archive_url=archive_url,
    )


def prepare_tiny_imagenet_validation_dir(
    data_dir: str | Path = "datasets/tiny-imagenet-200",
) -> Path:
    return TinyImageNetResNet18().prepare_validation_dir(data_dir=data_dir)


def ensure_tiny_imagenet_ready(
    data_dir: str | Path = "datasets/tiny-imagenet-200",
    download: bool = True,
) -> Path:
    return TinyImageNetResNet18().ensure_dataset_ready(
        data_dir=data_dir,
        download=download,
    )


def create_tinyimagenet_test_loader(
    data_dir: str | Path = "datasets/tiny-imagenet-200",
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = True,
    subset_stride: int | None = None,
    dataset_percentage: float | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    return TinyImageNetResNet18().create_test_loader(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        download=download,
        subset_stride=subset_stride,
        dataset_percentage=dataset_percentage,
        pin_memory=pin_memory,
    )


def create_tinyimagenet_calibration_loader(
    data_dir: str | Path = "datasets/tiny-imagenet-200",
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = True,
    subset_stride: int = 10,
    dataset_percentage: float | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    return TinyImageNetResNet18().create_calibration_loader(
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

    model = create_resnet18_tinyimagenet(pretrained=True)
    print("Tiny ImageNet ResNet-18 loaded successfully")
    print(f"Conv2d layers: {count_conv2d_layers(model)}")


if __name__ == "__main__":
    main()
