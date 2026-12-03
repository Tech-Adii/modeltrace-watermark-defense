from collections.abc import Callable

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from src.config import CIFAR10_MEAN, CIFAR10_STD, DATA_DIR


def training_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def pro_training_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), ratio=(0.5, 2.0)),
    ])


def evaluation_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def extraction_training_transform() -> transforms.Compose:
    """Label-preserving CIFAR augmentation for substitute training only."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.5, 2.0)),
    ])


def inference_transform() -> transforms.Compose:
    """Normalize arbitrary uploaded images to the CIFAR-10 input contract."""
    return transforms.Compose([
        transforms.Resize((32, 32), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def split_indices(total: int = 50_000, victim_size: int = 45_000) -> tuple[list[int], list[int]]:
    indices = torch.randperm(total, generator=torch.Generator().manual_seed(42)).tolist()
    return indices[:victim_size], indices[victim_size:]


def get_victim_train_set(download: bool = True, victim_size: int = 45_000) -> Dataset:
    dataset = datasets.CIFAR10(DATA_DIR, train=True, download=download, transform=training_transform())
    victim_indices, _ = split_indices(len(dataset), victim_size)
    return Subset(dataset, victim_indices)


def get_victim_train_validation_sets(download: bool = True, victim_size: int = 45_000,
                                     validation_size: int = 5_000,
                                     seed: int = 2026) -> tuple[Dataset, Dataset]:
    """Split only the victim partition; the extraction pool remains untouched."""
    if validation_size <= 0 or validation_size >= victim_size:
        raise ValueError("validation_size must be between 1 and victim_size - 1")
    train_dataset = datasets.CIFAR10(DATA_DIR, train=True, download=download,
                                     transform=pro_training_transform())
    validation_dataset = datasets.CIFAR10(DATA_DIR, train=True, download=False,
                                          transform=evaluation_transform())
    victim_indices, _ = split_indices(len(train_dataset), victim_size)
    order = torch.randperm(victim_size, generator=torch.Generator().manual_seed(seed)).tolist()
    validation_indices = [victim_indices[index] for index in order[:validation_size]]
    training_indices = [victim_indices[index] for index in order[validation_size:]]
    return Subset(train_dataset, training_indices), Subset(validation_dataset, validation_indices)


def get_query_pool(download: bool = True, victim_size: int = 45_000) -> Dataset:
    """Held-out inputs. Source labels are deliberately discarded at this boundary."""
    dataset = datasets.CIFAR10(DATA_DIR, train=True, download=download, transform=None)
    _, query_indices = split_indices(len(dataset), victim_size)
    return UnlabeledSubset(dataset, query_indices)


def get_test_set(download: bool = True) -> Dataset:
    return datasets.CIFAR10(DATA_DIR, train=False, download=download, transform=evaluation_transform())


class UnlabeledSubset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        image, _ = self.dataset[self.indices[index]]
        return image


class TensorTransformDataset(Dataset):
    def __init__(self, images: list, soft_labels: torch.Tensor, transform: Callable) -> None:
        self.images, self.soft_labels, self.transform = images, soft_labels, transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), self.soft_labels[index]
