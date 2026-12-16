"""PneumoniaMNIST loading and split checks.

The images come from the MedMNIST v2 package, which downloads one .npz file
(official train / val / test split) into `data/` on first use. Everything
else in the project works on plain numpy arrays, so the tests can run on
invented images without the download.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
CLASSES = ("normal", "pneumonia")


@dataclass
class Split:
    images: np.ndarray  # (n, h, w) uint8
    labels: np.ndarray  # (n,) int64, 1 = pneumonia


def load(dataset="pneumoniamnist", size=64, root="data"):
    """Return {split: Split} using MedMNIST's own download and split."""
    import medmnist
    from medmnist import INFO

    cls = getattr(medmnist, INFO[dataset]["python_class"])
    Path(root).mkdir(parents=True, exist_ok=True)
    out = {}
    for split in SPLITS:
        ds = cls(split=split, download=True, size=size, root=str(root))
        out[split] = Split(np.asarray(ds.imgs, dtype=np.uint8), np.asarray(ds.labels).reshape(-1).astype(np.int64))
    return out


def overlap(splits):
    """Count byte-identical images shared between each pair of splits.

    MedMNIST does not ship patient IDs, so patient-level separation cannot be
    checked directly. Exact duplicates across splits are the leak we *can*
    check.
    """
    hashes = {s: {hashlib.sha1(img.tobytes()).hexdigest() for img in d.images} for s, d in splits.items()}
    names = list(splits)
    return {
        f"{a}-{b}": len(hashes[a] & hashes[b])
        for i, a in enumerate(names)
        for b in names[i + 1:]
    }


def summary(splits):
    return {
        s: {"n": int(len(d.labels)), "pneumonia_share": float(d.labels.mean())}
        for s, d in splits.items()
    }


def to_tensor(images):
    """uint8 (n, h, w) -> float32 (n, 1, h, w) in [0, 1]."""
    import torch

    return torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
