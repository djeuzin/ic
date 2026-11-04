from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset
from torchvision import transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224


def default_transform(train: bool) -> transforms.Compose:
    """Augmentation only for training; deterministic for val/test/OOD."""
    ops = [transforms.Resize((IMG_SIZE, IMG_SIZE))]  # no-op if images are already 224x224
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)]
    return transforms.Compose(ops)


def get_dataloader(
    annotations_file: str,
    img_dir: str,
    batch_size: int,
    transform: transforms.Compose = None,
    train: bool = False,
) -> tuple[DataLoader, Dataset]:
    """
    Factory for DataLoader and Dataset torch objects.

    Parameters
    ----------
    annotations_file: path to the CSV with `filename` and `label` columns
    img_dir: folder containing the images
    batch_size: batch size
    transform: optional custom transform; defaults to default_transform(train)
    train: if True, use the class-balanced DogsetSampler and augmentation.
           If False (val/test/OOD), iterate over every sample exactly once,
           in order, with no augmentation.
    """
    ds = get_dataset(annotations_file, img_dir, transform, train)

    if train:
        sampler = DogsetSampler(ds.img_labels, batch_size)
        dl = DataLoader(ds, batch_sampler=sampler)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    return dl, ds


def get_dataset(
    annotations_file: str,
    img_dir: str,
    transform: transforms.Compose = None,
    train: bool = False,
) -> Dataset:
    return DogDataset(annotations_file, img_dir, transform, train)


class DogDataset(Dataset):
    def __init__(
        self,
        annotations_file: str,
        img_dir: str,
        transform: transforms.Compose = None,
        train: bool = False,
    ):
        df = pd.read_csv(annotations_file)
        self.img_labels = df["label"].tolist()
        self.img_paths = [os.path.join(img_dir, p) for p in df["filename"]]
        self.img_dir = img_dir
        self.transform = transform if transform is not None else default_transform(train)

    def __len__(self) -> int:
        return len(self.img_labels)

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.img_paths[index]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(self.img_labels[index], dtype=torch.long)
        return img, label


class DogsetSampler(BatchSampler):
    """Each batch holds `samples_per_class` images of every class, topped up
    with random extra images to reach `batch_size`. Training only: it resamples
    with replacement, so it does NOT visit every image once per pass."""

    def __init__(self, targets, batch_size, samples_per_class=1):
        self.targets = np.array(targets)
        self.classes = np.unique(self.targets)
        self.n_classes = len(self.classes)
        self.samples_per_class = samples_per_class
        self.batch_size = batch_size
        self.class_indices = {c: np.where(self.targets == c)[0] for c in self.classes}
        self.n_batches = len(targets) // self.batch_size

    def __iter__(self):
        for c in self.classes:
            np.random.shuffle(self.class_indices[c])

        pool_pointers = {c: 0 for c in self.classes}

        for _ in range(self.n_batches):
            batch = []

            for c in self.classes:
                for _ in range(self.samples_per_class):
                    idx = self.class_indices[c][pool_pointers[c]]
                    batch.append(int(idx))

                    pool_pointers[c] += 1
                    if pool_pointers[c] >= len(self.class_indices[c]):
                        np.random.shuffle(self.class_indices[c])
                        pool_pointers[c] = 0

            remaining_slots = self.batch_size - len(batch)
            if remaining_slots > 0:
                # extras must not duplicate images already in this batch
                candidates = np.setdiff1d(np.arange(len(self.targets)), batch)
                extra = np.random.choice(candidates, size=remaining_slots, replace=False)
                batch.extend(extra.tolist())

            np.random.shuffle(batch)
            yield batch[: self.batch_size]  # guards against n_classes > batch_size

    def __len__(self):
        return self.n_batches