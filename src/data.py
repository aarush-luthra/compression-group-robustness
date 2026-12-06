"""Waterbirds loader using the official split in metadata.csv.

Expected layout (the standard Sagawa et al. release):
    <root>/metadata.csv      columns: img_id,img_filename,y,split,place,place_filename
    <root>/<img_filename>    images
split: 0=train, 1=val, 2=test.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T

from .metrics import make_group
from .splits import get_or_create_val_split

SPLITS = {"train": 0, "val": 1, "test": 2}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_transform():
    """ONE preprocessing pipeline shared by every model and every split.
    No augmentation, so all compared models see identical inputs."""
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class Waterbirds(Dataset):
    """`cache=True` decodes and resizes every image once into RAM as uint8
    (about 1.8 GB for all splits); output tensors are identical to the uncached
    path. Use it with num_workers=0 (each worker would hold its own copy)."""

    def __init__(self, root, split, transform=None, cache=False):
        meta = pd.read_csv(os.path.join(root, "metadata.csv"))
        meta = meta[meta["split"] == SPLITS[split]].reset_index(drop=True)
        self.root = root
        self.files = meta["img_filename"].tolist()
        self.y = meta["y"].to_numpy()
        self.place = meta["place"].to_numpy()
        self.group = make_group(self.y, self.place)
        self.transform = transform or get_transform()
        self.cache = None
        if cache:
            assert transform is None, "cache assumes the shared default transform"
            with ThreadPoolExecutor(8) as ex:
                self.cache = list(ex.map(self._load_resized, range(len(self.files))))
            self._norm = T.Normalize(MEAN, STD)

    def _load_resized(self, i):
        img = Image.open(os.path.join(self.root, self.files[i])).convert("RGB")
        img = T.Resize((224, 224))(img)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).contiguous()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if self.cache is not None:
            x = self._norm(self.cache[i].float().div_(255))
            return x, int(self.y[i]), int(self.group[i])
        img = Image.open(os.path.join(self.root, self.files[i])).convert("RGB")
        return self.transform(img), int(self.y[i]), int(self.group[i])


def group_counts(ds):
    return {g: int((ds.group == g).sum()) for g in range(4)}


def get_loaders(root, batch_size=64, num_workers=2, seed=0, val_split_path="results/val_split.json",
                cache=False):
    g = torch.Generator().manual_seed(seed)
    if cache:
        num_workers = 0
    pin = torch.cuda.is_available()
    mk = lambda ds, shuffle: DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin,
        generator=g if shuffle else None)
    val_ds = Waterbirds(root, "val", cache=cache)
    va_idx, vb_idx = get_or_create_val_split(val_ds.group, path=val_split_path)
    return {
        "train": mk(Waterbirds(root, "train", cache=cache), True),
        "val": mk(val_ds, False),
        "val_a": mk(Subset(val_ds, va_idx), False),
        "val_b": mk(Subset(val_ds, vb_idx), False),
        "test": mk(Waterbirds(root, "test", cache=cache), False),
    }
