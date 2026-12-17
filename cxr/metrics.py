"""Calibration and selective-prediction metrics.

Same definitions as in llm-answer-or-escalate: `correct` is a boolean array
(prediction == label) and `conf` a float array in [0, 1], where higher
confidence should mean "more likely to be right".
"""

import numpy as np


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs, labels):
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier(probs, labels):
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def accuracy(correct):
    return float(np.mean(correct))


def auroc(scores, labels):
    """Area under the ROC curve via the rank-sum formula (ties get average ranks)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confident_error_rate(correct, conf, threshold=0.9):
    """Share of all cases predicted wrongly with confidence >= threshold."""
    return float(np.mean(~correct & (conf >= threshold)))


def reliability(correct, conf, bins=10):
    """Per equal-width bin: (count, mean confidence, accuracy); NaN for empty bins."""
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    count = np.bincount(idx, minlength=bins)
    mean_conf = np.full(bins, np.nan)
    acc = np.full(bins, np.nan)
    for b in range(bins):
        m = idx == b
        if m.any():
            mean_conf[b], acc[b] = conf[m].mean(), correct[m].mean()
    return count, mean_conf, acc


def ece(correct, conf, bins=10):
    """Expected calibration error with equal-width bins."""
    count, mean_conf, acc = reliability(correct, conf, bins)
    m = count > 0
    return float((count[m] / count.sum() * np.abs(acc[m] - mean_conf[m])).sum())


def risk_coverage(correct, conf):
    """Answer the most confident cases first.

    Returns (coverage, risk): after keeping the top i cases, coverage is i / n
    and risk is the error rate among those i.
    """
    order = np.argsort(-conf, kind="stable")
    errors = np.cumsum(~correct[order])
    kept = np.arange(1, len(correct) + 1)
    return kept / len(correct), errors / kept


def aurc(correct, conf):
    """Area under the risk-coverage curve. Lower is better."""
    _, risk = risk_coverage(correct, conf)
    return float(risk.mean())


def errors_caught(correct, conf, escalation_rate):
    """Escalate the least confident share of cases; what share of all errors does that catch?"""
    wrong = ~correct
    if not wrong.any():
        return float("nan")
    n_escalated = int(round(escalation_rate * len(correct)))
    escalated = np.argsort(conf, kind="stable")[:n_escalated]
    return float(wrong[escalated].sum() / wrong.sum())


def risk_at_coverage(correct, conf, coverage):
    """Error rate among the cases kept when only `coverage` of them are answered."""
    n_kept = max(1, int(round(coverage * len(correct))))
    kept = np.argsort(-conf, kind="stable")[:n_kept]
    return float((~correct[kept]).mean())


def bootstrap_ci(stat, *arrays, n=1000, seed=0, alpha=0.05):
    """Percentile CI from resampling cases with replacement."""
    rng = np.random.default_rng(seed)
    size = len(arrays[0])
    values = []
    for _ in range(n):
        i = rng.integers(0, size, size)
        values.append(stat(*(a[i] for a in arrays)))
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():  # e.g. errors_caught when a resample has no errors
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
