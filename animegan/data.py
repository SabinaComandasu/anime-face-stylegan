"""Anime Face Dataset loading (https://www.kaggle.com/datasets/soumikrakshit/anime-faces)."""
import glob
import os

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

KAGGLE_DATASET = "soumikrakshit/anime-faces"


def download_dataset():
    """Download the dataset with kagglehub and return the local folder."""
    import kagglehub
    return kagglehub.dataset_download(KAGGLE_DATASET)


class AnimeFaces(Dataset):
    """All images found recursively under `root`, scaled to [-1, 1].

    The Kaggle download contains the same images in two folders. With
    `dedupe=True` files with the same name and size are kept only once.
    """

    EXTS = ("png", "jpg", "jpeg")

    def __init__(self, root, image_size=64, hflip=True, dedupe=False):
        self.files = sorted(
            f for e in self.EXTS
            for f in glob.glob(os.path.join(root, "**", f"*.{e}"), recursive=True)
        )
        if not self.files:
            raise FileNotFoundError(f"No images found under {root!r}")
        if dedupe:
            seen, unique = set(), []
            for f in self.files:
                key = (os.path.basename(f), os.path.getsize(f))
                if key not in seen:
                    seen.add(key)
                    unique.append(f)
            self.files = unique
        tf = [T.Resize(image_size), T.CenterCrop(image_size)]
        if hflip:
            tf.append(T.RandomHorizontalFlip())
        tf += [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
        self.transform = T.Compose(tf)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as img:
            return self.transform(img.convert("RGB"))


def make_loader(root, batch_size, image_size=64, num_workers=2, seed=0, hflip=True, dedupe=False):
    ds = AnimeFaces(root, image_size, hflip=hflip, dedupe=dedupe)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=num_workers > 0,
    )
