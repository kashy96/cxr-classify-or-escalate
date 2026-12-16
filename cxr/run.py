"""Train one model per seed and store its raw logits.

    python -m cxr.run            # full run (3 seeds)
    python -m cxr.run --quick    # 2 epochs, seed 0 only, written to results_quick/

Writes to results/raw/: one CSV of val and test logits per seed, one training
history per seed, and data.json (split sizes, class balance, duplicate check,
run times, library versions). `python -m cxr.report` turns these into numbers
and figures.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data
from .model import predict_logits, set_seed, train


def predictions_frame(model, splits):
    frames = []
    for split in ("val", "test"):
        logits = predict_logits(model, splits[split].images)
        frames.append(pd.DataFrame({
            "split": split,
            "index": np.arange(len(logits)),
            "label": splits[split].labels,
            "logit_normal": logits[:, 0],
            "logit_pneumonia": logits[:, 1],
        }))
    return pd.concat(frames, ignore_index=True)


def run(splits, cfg):
    raw = Path(cfg["output_dir"]) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    info = {"splits": data.summary(splits), "duplicates_across_splits": data.overlap(splits), "seconds_per_seed": {}}
    for seed in cfg["seeds"]:
        set_seed(seed, cfg.get("threads"))
        start = time.perf_counter()
        model, history = train(splits["train"], splits["val"], cfg["train"], seed)
        info["seconds_per_seed"][str(seed)] = round(time.perf_counter() - start, 1)
        pd.DataFrame(history).to_csv(raw / f"history_seed{seed}.csv", index=False)
        predictions_frame(model, splits).to_csv(raw / f"predictions_seed{seed}.csv", index=False, float_format="%.6f")
        best = min(history, key=lambda h: h["val_loss"])
        print(f"seed {seed}: best epoch {best['epoch']}, val loss {best['val_loss']:.4f}, "
              f"val acc {best['val_acc']:.4f}, {info['seconds_per_seed'][str(seed)]} s")
    import torch

    info["versions"] = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}
    info["n_parameters"] = sum(p.numel() for p in model.parameters())
    (raw / "data.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--quick", action="store_true", help="2 epochs, seed 0, output to results_quick/")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.quick:
        cfg["seeds"], cfg["train"]["epochs"], cfg["output_dir"] = cfg["seeds"][:1], 2, "results_quick"
    d = cfg["data"]
    splits = data.load(d["dataset"], d["size"], d["root"])
    for name, s in data.summary(splits).items():
        print(f"{name}: {s['n']} images, {s['pneumonia_share']:.1%} pneumonia")
    print("byte-identical images shared between splits:", data.overlap(splits))
    run(splits, cfg)


if __name__ == "__main__":
    main()
