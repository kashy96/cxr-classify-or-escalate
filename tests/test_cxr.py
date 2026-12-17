"""Offline tests: invented images and logits, no download."""

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from cxr import data, metrics as M
from cxr.calibration import fit_temperature
from cxr.examples import pick
from cxr.model import SmallCNN, random_shift
from cxr.run import run
from cxr.report import report


def fake_splits(sizes=(200, 60, 60), side=16, seed=0):
    """Invented 'pneumonia' images carry a bright square, so a CNN can learn the task."""
    rng = np.random.default_rng(seed)
    out = {}
    for split, n in zip(data.SPLITS, sizes):
        labels = rng.integers(0, 2, n)
        img = rng.normal(100, 20, (n, side, side))
        img[labels == 1, 4:12, 4:12] += 80
        out[split] = data.Split(np.clip(img, 0, 255).astype(np.uint8), labels.astype(np.int64))
    return out


def test_metrics_basics():
    correct = np.array([True, True, False, False])
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    assert M.accuracy(correct) == 0.5
    assert M.errors_caught(correct, conf, 0.5) == 1.0
    assert M.errors_caught(correct, conf, 0.25) == 0.5
    assert M.confident_error_rate(correct, conf, 0.8) == 0.0
    cov, risk = M.risk_coverage(correct, conf)
    assert risk[0] == 0.0 and risk[-1] == 0.5
    assert M.aurc(correct, conf) < M.aurc(correct, 1 - conf)
    assert M.ece(np.array([True, False]), np.array([0.5, 0.5])) == 0.0
    assert M.risk_at_coverage(correct, conf, 0.5) == 0.0


def test_ece_known_value():
    # one bin, confidence 0.9, accuracy 0.5 -> ECE 0.4
    correct = np.array([True, False, True, False])
    assert M.ece(correct, np.full(4, 0.9)) == pytest.approx(0.4)


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 60).astype(float)  # many ties
    y = rng.integers(0, 2, 60)
    pos, neg = s[y == 1], s[y == 0]
    pairwise = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert M.auroc(s, y) == pytest.approx(pairwise)


def test_softmax_nll_brier():
    p = M.softmax(np.array([[0.0, 0.0], [10.0, -10.0]]))
    assert np.allclose(p.sum(1), 1) and p[0, 0] == pytest.approx(0.5)
    assert M.nll(p, np.array([0, 0])) == pytest.approx(np.log(2) / 2, rel=1e-6)
    assert M.brier(np.array([[1.0, 0.0]]), np.array([0])) == 0.0


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (5000, 2))
    labels = (rng.random(5000) < M.softmax(z)[:, 1]).astype(int)
    t = fit_temperature(3.0 * z, labels)  # logits 3x too sharp -> T near 3
    assert 2.7 < t < 3.3


def test_temperature_keeps_ranking_and_accuracy():
    rng = np.random.default_rng(2)
    logits = rng.normal(0, 3, (200, 2))
    labels = rng.integers(0, 2, 200)
    a, b = M.softmax(logits, 1.0), M.softmax(logits, 2.5)
    assert (a.argmax(1) == b.argmax(1)).all()
    ca, cb = a.argmax(1) == labels, b.argmax(1) == labels
    assert M.aurc(ca, a.max(1)) == pytest.approx(M.aurc(cb, b.max(1)))


def test_overlap_finds_exact_duplicates():
    s = fake_splits()
    s["test"].images[0] = s["train"].images[5]
    assert data.overlap(s) == {"train-val": 0, "train-test": 1, "val-test": 0}


def test_model_and_shift_shapes():
    x = torch.rand(5, 1, 28, 28)
    shifted = random_shift(x, 3, torch.Generator().manual_seed(0))
    assert shifted.shape == x.shape
    assert SmallCNN()(x).shape == (5, 2)


def test_bootstrap_ci_contains_point_estimate():
    correct = np.random.default_rng(0).random(300) < 0.8
    lo, hi = M.bootstrap_ci(M.accuracy, correct, n=300)
    assert lo < M.accuracy(correct) < hi


def test_end_to_end(tmp_path):
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["output_dir"] = str(tmp_path / "results")
    cfg["figures_dir"] = str(tmp_path / "figures")
    cfg["seeds"] = [0, 1]
    cfg["train"]["epochs"] = 5
    cfg["train"]["batch_size"] = 16
    cfg["report"]["bootstrap"] = 50
    splits = fake_splits()
    run(splits, cfg)
    first = pd.read_csv(tmp_path / "results/raw/predictions_seed0.csv")
    assert set(first["split"]) == {"val", "test"}

    # same seed, same numbers
    cfg2 = dict(cfg, output_dir=str(tmp_path / "again"), seeds=[0])
    run(splits, cfg2)
    again = pd.read_csv(tmp_path / "again/raw/predictions_seed0.csv")
    pd.testing.assert_frame_equal(first, again)

    report(cfg)
    summary = pd.read_csv(tmp_path / "results/summary.csv")
    test_rows = summary[summary["split"] == "test"]
    assert len(test_rows) == 4
    assert test_rows["accuracy"].min() > 0.7  # brightness is learnable
    for f in ("reliability_test", "risk_coverage", "errors_caught", "confidence_hist", "training_curves"):
        assert (tmp_path / "figures" / f"{f}.png").exists()
    assert "Bootstrap" in (tmp_path / "results/RESULTS.md").read_text(encoding="utf-8")


def test_examples_pick_rows():
    correct = np.array([True, False, True, False, True])
    conf = np.array([0.55, 0.99, 0.95, 0.6, 0.51])
    least, confident_wrong, confident_right = pick(correct, conf, 2)
    assert list(least) == [4, 0]
    assert list(confident_wrong) == [1, 3]
    assert list(confident_right) == [2, 0]


def test_bootstrap_all_nan_is_quiet():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = M.bootstrap_ci(lambda c: float("nan"), np.ones(5, bool), n=10)
    assert np.isnan(lo) and np.isnan(hi)
