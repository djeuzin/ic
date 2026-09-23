from __future__ import annotations
import pandas as pd
import os
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, BatchSampler
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import re

def get_dataloader(
        annotations_file: str, 
        img_dir: str, 
        batch_size: int, 
        transform: transforms.Compose = None
    ) -> tuple[DataLoader, Dataset]:
    """
    Factory for PetFace DataLoader and Dataset torch objects.

    Parameters
    ----------
    annotations_file: str
        Path to the file of the dataset annotations
    img_dir: str
        Folder containing the images used
    batch_size: int
        Size of batches used in training
    transform: transforms.Compose
        Pre-processing transforms used on the data set

    Returns
    -------
    tuple[DataLoader, Dataset]
        DataLoader and Dataset torch objects used for inference
    """
    ds = get_dataset(annotations_file, img_dir, transform)

    sampler = DogsetSampler(ds.img_labels, batch_size)

    dl = DataLoader(ds, batch_sampler=sampler)

    return dl, ds
    

def get_dataset(annotations_file: str, img_dir: str, transofrm: transforms.Compose = None):
    """
    Factory a DataSet torch object of the files used.
    
    Parameters
    ----------
    annotations_file: str
        Path to the file of the dataset annotations
    img_dir: str
        Folder containing the images used
    transform: transforms.Compose
        Pre-processing transforms used on the data set

    Returns
    -------
    DataLoader
        DataLoader torch objects used for inference
    """
    return DogDataset(annotations_file, img_dir, transofrm)

class DogDataset(Dataset):
  def __init__(self, annotations_file: str, img_dir: str, transform: transforms.Compose = None):
    df = pd.read_csv(annotations_file)
    self.img_labels = df['label'].tolist()
    self.img_paths = [os.path.join(img_dir, p) for p in df['filename']]
    self.img_dir = img_dir
    self.transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

  def __len__(self) -> int:
    return len(self.img_labels)

  def __getitem__(self, index) -> tuple[any, int]:
    label = self.img_labels[index]
    img_path = self.img_paths[index]

    img = Image.open(img_path).convert('RGB')
    img = self.transform(img)
    label = torch.tensor(label, dtype=torch.long)

    return img, label

class DogsetSampler(BatchSampler):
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
                all_indices = np.arange(len(self.targets))
                extra_indices = np.random.choice(all_indices, size=remaining_slots, replace=False)
                batch.extend(extra_indices.to_list())

            np.random.shuffle(batch)
            yield batch 
    
    def __len__(self):
        return self.n_batches