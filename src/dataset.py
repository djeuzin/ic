import pandas as pd
import os
from __future__ import annotations
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import re

def get_dataloader(
	annotations_file: str, 
	img_dir: str, batch: int, 
	transform: transforms.Compose = None
	) -> (DataLoader, Dataset):
	ds = get_dataset(annotations_file, img_dir, transform)

	dl = DataLoader(ds, batch_size=batch, shuffle=True)

	return dl, ds
	

def get_dataset(annotations_file: str, img_dir: str, transofrm: transforms.Compose = None):
	return DogDataset(annotations_file, img_dir, transform)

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