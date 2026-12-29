"""Paired image dataset for DDSMNet."""

from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def image_tensor(path, size=256):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(array.copy())


class ChangeDataset(Dataset):
    def __init__(self, root, split, size=256, augment=False):
        self.folder = Path(root) / split
        self.size = size
        self.augment = augment
        for subdir in ("A", "B", "label"):
            if not (self.folder / subdir).is_dir():
                raise FileNotFoundError(self.folder / subdir)
        self.names = sorted(p.name for p in (self.folder / "A").iterdir()
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
        if not self.names:
            raise ValueError(f"No images in {self.folder / 'A'}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        a = image_tensor(self.folder / "A" / name, self.size)
        b = image_tensor(self.folder / "B" / name, self.size)
        label_path = self.folder / "label" / (Path(name).stem + ".png")
        if not label_path.exists():
            label_path = self.folder / "label" / name
        with Image.open(label_path) as image:
            mask = image.convert("L").resize((self.size, self.size), Image.Resampling.NEAREST)
            label = torch.from_numpy((np.asarray(mask) > 0).astype(np.int64).copy())
        if self.augment:
            if random.random() < 0.5:
                a, b, label = (x.flip(-1) for x in (a, b, label))
            if random.random() < 0.5:
                a, b, label = (x.flip(-2) for x in (a, b, label))
            turns = random.randrange(4)
            a, b, label = (torch.rot90(x, turns, (-2, -1)) for x in (a, b, label))
        return a, b, label, name
