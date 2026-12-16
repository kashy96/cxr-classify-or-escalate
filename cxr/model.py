"""A small CNN and its training loop, sized for a laptop CPU."""

import copy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .data import to_tensor


def set_seed(seed, threads=None):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


class SmallCNN(nn.Module):
    """Three conv blocks, global average pooling, one linear layer (72,146 parameters)."""

    def __init__(self, n_classes=2, dropout=0.3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def random_shift(x, max_shift, gen):
    """Translate each image by up to max_shift pixels (zero padding)."""
    if max_shift <= 0:
        return x
    n, _, h, w = x.shape
    padded = F.pad(x, (max_shift,) * 4)
    dx = torch.randint(0, 2 * max_shift + 1, (n,), generator=gen)
    dy = torch.randint(0, 2 * max_shift + 1, (n,), generator=gen)
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


@torch.no_grad()
def predict_logits(model, images, batch_size=512):
    model.eval()
    x = to_tensor(images)
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]).numpy()


def train(train_split, val_split, cfg, seed):
    """Train with Adam; keep the epoch with the lowest validation loss.

    Returns (model, history) where history has one dict per epoch.
    """
    gen = torch.Generator().manual_seed(seed)
    model = SmallCNN(dropout=cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x = to_tensor(train_split.images)
    y = torch.from_numpy(train_split.labels)
    y_val = torch.from_numpy(val_split.labels)

    best, best_loss, history = None, float("inf"), []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        total = 0.0
        for i in range(0, len(x), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            xb = random_shift(x[idx], cfg["max_shift"], gen)
            loss = F.cross_entropy(model(xb), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_logits = torch.from_numpy(predict_logits(model, val_split.images))
        val_loss = F.cross_entropy(val_logits, y_val).item()
        val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total / len(x), "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best_loss:
            best_loss, best = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model, history
