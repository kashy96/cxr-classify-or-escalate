"""Show real test X-rays: what gets escalated and what slips through.

    python -m cxr.examples

Needs the downloaded data (run `python -m cxr.run` first) and
results/raw/predictions_seed0.csv. Writes figures/examples.png with three
rows of test images for the main model (seed 0, temperature-scaled):

1. the least-confident images (these would go to a radiologist),
2. the most-confident errors (these escalation would not catch),
3. the most-confident correct predictions, for comparison.

PneumoniaMNIST is CC BY 4.0 (MedMNIST v2, Yang et al. 2023; source images
Kermany et al. 2018).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import data, metrics as M  # noqa: E402
from .calibration import fit_temperature  # noqa: E402

INK, INK2 = "#191919", "#666666"


def fmt(p):
    return ">0.999" if p > 0.9995 else f"{p:.3f}"


def pick(correct, conf, per_row):
    """Indices for the three rows, ordered as described in the module docstring."""
    order = np.argsort(conf, kind="stable")
    least = order[:per_row]
    wrong = np.where(~correct)[0]
    confident_wrong = wrong[np.argsort(-conf[wrong], kind="stable")][:per_row]
    right = np.where(correct)[0]
    confident_right = right[np.argsort(-conf[right], kind="stable")][:per_row]
    return least, confident_wrong, confident_right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--per-row", type=int, default=6)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seed = cfg["seeds"][0]
    df = pd.read_csv(Path(cfg["output_dir"]) / "raw" / f"predictions_seed{seed}.csv")
    logits = lambda g: g[["logit_normal", "logit_pneumonia"]].to_numpy()  # noqa: E731
    val, test = df[df.split == "val"], df[df.split == "test"].sort_values("index")
    t = fit_temperature(logits(val), val["label"].to_numpy())
    probs = M.softmax(logits(test), t)
    labels = test["label"].to_numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == labels

    d = cfg["data"]
    images = data.load(d["dataset"], d["size"], d["root"])["test"]
    assert (images.labels == labels).all(), "predictions do not match the downloaded test split"

    rows = pick(correct, conf, args.per_row)
    titles = (
        "Least confident: escalated to a radiologist",
        "Most confident errors: escalation does not catch these",
        "Most confident correct predictions",
    )
    fig, axes = plt.subplots(3, args.per_row, figsize=(1.6 * args.per_row, 6.4))
    for r, (idx, title) in enumerate(zip(rows, titles)):
        for c in range(args.per_row):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(idx):
                continue
            i = idx[c]
            ax.imshow(images.images[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"true: {data.CLASSES[labels[i]]}\npred: {data.CLASSES[pred[i]]} {fmt(conf[i])}",
                fontsize=7, color=INK if correct[i] else "#c0392b",
            )
        axes[r, 0].text(-0.08, 1.38, title, transform=axes[r, 0].transAxes, fontsize=10, color=INK)
    fig.suptitle(
        f"PneumoniaMNIST test images ({d['size']}x{d['size']}), seed {seed}, confidence after temperature scaling",
        fontsize=10, color=INK2, y=0.995)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02, hspace=0.75, wspace=0.12)
    out = Path(cfg["figures_dir"]) / "examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
