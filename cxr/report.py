"""Turn the raw logits into tables and figures.

    python -m cxr.report

Reads results/raw/, writes results/summary.csv, results/RESULTS.md and the
figures in figures/. Temperature is always fitted on the validation split and
evaluated on the test split.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import metrics as M  # noqa: E402
from .calibration import fit_temperature  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"


def load(raw_dir, seeds):
    out = {}
    for seed in seeds:
        df = pd.read_csv(Path(raw_dir) / f"predictions_seed{seed}.csv")
        out[seed] = {
            split: (g[["logit_normal", "logit_pneumonia"]].to_numpy(), g["label"].to_numpy())
            for split, g in df.groupby("split")
        }
    return out


def scores(probs, labels):
    """Prediction, correctness and confidence (max class probability)."""
    pred = probs.argmax(1)
    return pred, pred == labels, probs.max(1)


def evaluate(probs, labels, rep):
    pred, correct, conf = scores(probs, labels)
    row = {
        "accuracy": M.accuracy(correct),
        "auroc": M.auroc(probs[:, 1], labels),
        "nll": M.nll(probs, labels),
        "brier": M.brier(probs, labels),
        "ece": M.ece(correct, conf, rep["bins"]),
        "aurc": M.aurc(correct, conf),
        "confident_errors": M.confident_error_rate(correct, conf, rep["confident_threshold"]),
        "n_errors": int((~correct).sum()),
        "false_negatives": int(((pred == 0) & (labels == 1)).sum()),
        "false_positives": int(((pred == 1) & (labels == 0)).sum()),
    }
    for k in rep["escalation_rates"]:
        row[f"caught@{int(k * 100)}"] = M.errors_caught(correct, conf, k)
    return row


def per_seed_table(runs, rep):
    rows, calibrated = [], {}
    for seed, r in runs.items():
        (lv, yv), (lt, yt) = r["val"], r["test"]
        t = fit_temperature(lv, yv)
        calibrated[seed] = (M.softmax(lt, t), M.softmax(lv, t))
        for split, (logits, y) in (("val", r["val"]), ("test", r["test"])):
            for name, temp in (("uncalibrated", 1.0), ("temperature", t)):
                row = {"model": f"seed {seed}", "split": split, "calibration": name, "T": temp, "n": len(y)}
                row.update(evaluate(M.softmax(logits, temp), y, rep))
                rows.append(row)
    return pd.DataFrame(rows), calibrated


def ensemble(calibrated, runs):
    """Mean of the per-seed temperature-scaled probabilities."""
    probs_test = np.mean([c[0] for c in calibrated.values()], axis=0)
    probs_val = np.mean([c[1] for c in calibrated.values()], axis=0)
    first = next(iter(runs.values()))
    return probs_test, first["test"][1], probs_val, first["val"][1]


def bootstrap_main(probs_unc, probs_cal, probs_ens, labels, rep):
    """CIs on the test split for the main model, and paired differences."""
    n, bins = rep["bootstrap"], rep["bins"]
    _, c_unc, f_unc = scores(probs_unc, labels)
    _, c_cal, f_cal = scores(probs_cal, labels)
    _, c_ens, f_ens = scores(probs_ens, labels)
    ci = {
        "accuracy": M.bootstrap_ci(M.accuracy, c_unc, n=n),
        "ece_uncalibrated": M.bootstrap_ci(lambda c, f: M.ece(c, f, bins), c_unc, f_unc, n=n),
        "ece_temperature": M.bootstrap_ci(lambda c, f: M.ece(c, f, bins), c_cal, f_cal, n=n),
        "ece_uncalibrated_minus_temperature": M.bootstrap_ci(
            lambda a, b, c, d: M.ece(a, b, bins) - M.ece(c, d, bins), c_unc, f_unc, c_cal, f_cal, n=n),
        "aurc": M.bootstrap_ci(M.aurc, c_cal, f_cal, n=n),
        "aurc_ensemble": M.bootstrap_ci(M.aurc, c_ens, f_ens, n=n),
        "aurc_single_minus_ensemble": M.bootstrap_ci(
            lambda a, b, c, d: M.aurc(a, b) - M.aurc(c, d), c_cal, f_cal, c_ens, f_ens, n=n),
        "auroc": M.bootstrap_ci(lambda p, y: M.auroc(p, y), probs_cal[:, 1], labels, n=n),
    }
    for k in rep["escalation_rates"]:
        ci[f"caught@{int(k * 100)}"] = M.bootstrap_ci(lambda c, f: M.errors_caught(c, f, k), c_cal, f_cal, n=n)
        ci[f"caught@{int(k * 100)}_ensemble"] = M.bootstrap_ci(
            lambda c, f: M.errors_caught(c, f, k), c_ens, f_ens, n=n)
    return ci


def escalation_table(probs, labels, rates):
    """For each escalation rate: errors caught, missed pneumonia caught, risk on the rest."""
    pred, correct, conf = scores(probs, labels)
    fn = (pred == 0) & (labels == 1)
    order = np.argsort(conf, kind="stable")
    rows = []
    for k in rates:
        n_esc = int(round(k * len(labels)))
        esc = np.zeros(len(labels), bool)
        esc[order[:n_esc]] = True
        rows.append({
            "escalated_pct": 100 * k,
            "n_escalated": n_esc,
            "errors_caught": int((~correct & esc).sum()),
            "errors_total": int((~correct).sum()),
            "missed_pneumonia_caught": int((fn & esc).sum()),
            "missed_pneumonia_total": int(fn.sum()),
            "error_rate_on_kept_pct": 100 * float((~correct[~esc]).mean()),
        })
    return pd.DataFrame(rows)


# ---------- figures ----------

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_reliability(probs_unc, probs_cal, labels, t, bins, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, probs, title, color in (
        (axes[0], probs_unc, "Before (T = 1)", BLUE),
        (axes[1], probs_cal, f"After temperature scaling (T = {t:.3f})", ORANGE),
    ):
        _, correct, conf = scores(probs, labels)
        count, mean_conf, acc = M.reliability(correct, conf, bins)
        edges = np.linspace(0, 1, bins + 1)
        m = count > 0
        ax.bar(edges[:-1][m], acc[m], width=1 / bins - 0.006, align="edge", color=color, label="accuracy in bin")
        ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1.2, label="perfect calibration")
        for e, a, c in zip(edges[:-1][m], acc[m], count[m]):
            ax.text(e + 0.5 / bins, a + 0.015, f"{c}", ha="center", fontsize=7, color=INK2)
        ax.set_title(f"{title}\nECE = {M.ece(correct, conf, bins):.4f}", fontsize=10, color=INK)
        ax.set_xlabel("confidence (max class probability)", color=INK2, fontsize=9)
        ax.set_xlim(0.4, 1.0)
        ax.set_ylim(0, 1.08)
        _style(ax)
    axes[0].set_ylabel("accuracy", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Reliability on the test split, seed 0 (numbers = images per bin)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_risk_coverage(curves, labels_correct, path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, (correct, conf), color in curves:
        cov, risk = M.risk_coverage(correct, conf)
        ax.plot(cov, 100 * risk, color=color, linewidth=2, label=f"{name} (AURC {M.aurc(correct, conf):.4f})")
    correct = labels_correct
    ax.axhline(100 * (~correct).mean(), color=GREY, linestyle="--", linewidth=1.2, label="random order (seed 0)")
    n_err = (~correct).sum()
    cov = np.arange(1, len(correct) + 1) / len(correct)
    oracle = np.maximum(0, np.arange(1, len(correct) + 1) - (len(correct) - n_err)) / np.arange(1, len(correct) + 1)
    ax.plot(cov, 100 * oracle, color=GREY, linewidth=1, linestyle=":", label="oracle (errors last)")
    ax.set_xlabel("coverage (share of test images answered by the model)", color=INK2, fontsize=9)
    ax.set_ylabel("error rate among answered (%)", color=INK2, fontsize=9)
    ax.set_title("Risk-coverage on the test split", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_errors_caught(curves, path, max_rate=0.5):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    rates = np.linspace(0, max_rate, 101)
    for name, (correct, conf), color in curves:
        ax.plot(100 * rates, [100 * M.errors_caught(correct, conf, r) for r in rates],
                color=color, linewidth=2, label=name)
    ax.plot(100 * rates, 100 * rates, color=GREY, linestyle="--", linewidth=1.2, label="random escalation")
    ax.set_xlabel("least-confident test images sent to a radiologist (%)", color=INK2, fontsize=9)
    ax.set_ylabel("share of all model errors caught (%)", color=INK2, fontsize=9)
    ax.set_title("Errors caught by escalation", fontsize=11, color=INK)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_confidence(probs, labels, path):
    _, correct, conf = scores(probs, labels)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bins = np.linspace(0.5, 1.0, 26)
    ax.hist([conf[correct], conf[~correct]], bins=bins, stacked=True, color=[BLUE, ORANGE], rwidth=0.9,
            label=[f"correct (n = {correct.sum()})", f"wrong (n = {(~correct).sum()})"])
    ax.set_yscale("log")
    ax.set_xlabel("confidence after temperature scaling", color=INK2, fontsize=9)
    ax.set_ylabel("test images, stacked (log scale)", color=INK2, fontsize=9)
    ax.set_title("Confidence of correct and wrong predictions, seed 0", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_training(raw_dir, seeds, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    colors = [BLUE, ORANGE, "#00b894"]
    for seed, color in zip(seeds, colors):
        h = pd.read_csv(Path(raw_dir) / f"history_seed{seed}.csv")
        axes[0].plot(h["epoch"], h["train_loss"], color=color, linewidth=1.2, linestyle="--")
        axes[0].plot(h["epoch"], h["val_loss"], color=color, linewidth=2, label=f"seed {seed}")
        axes[1].plot(h["epoch"], 100 * h["val_acc"], color=color, linewidth=2, label=f"seed {seed}")
    axes[0].set_title("Loss (solid = val, dashed = train)", fontsize=10, color=INK)
    axes[1].set_title("Validation accuracy (%)", fontsize=10, color=INK)
    for ax in axes:
        ax.set_xlabel("epoch", color=INK2, fontsize=9)
        _style(ax)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- markdown ----------

def _f(x, d=4):
    return f"{x:.{d}f}"


def _ci(ci, d=4, scale=1.0):
    return f"[{ci[0] * scale:.{d}f}, {ci[1] * scale:.{d}f}]"


def write_markdown(path, info, table, ci, esc_single, esc_ens, ens_row, rep):
    lines = ["# Results", "", "Generated by `python -m cxr.report` from `results/raw/`. Do not edit by hand.", ""]
    lines += ["## Data", "", "| Split | Images | Pneumonia share |", "|---|---|---|"]
    for s, d in info["splits"].items():
        lines.append(f"| {s} | {d['n']} | {d['pneumonia_share']:.4f} |")
    lines += ["", f"Byte-identical images shared between splits: {info['duplicates_across_splits']}", ""]
    lines += [f"Training time per seed (s): {info['seconds_per_seed']}; "
              f"parameters: {info['n_parameters']}; versions: {info['versions']}", ""]

    lines += ["## Every model, split and calibration", ""]
    cols = ["model", "split", "calibration", "T", "accuracy", "auroc", "nll", "brier", "ece", "aurc",
            "confident_errors", "n_errors", "false_negatives", "false_positives"] + \
           [f"caught@{int(k * 100)}" for k in rep["escalation_rates"]]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in table[cols].iterrows():
        lines.append("| " + " | ".join(_f(v) if isinstance(v, float) else str(v) for v in r) + " |")
    lines.append("")
    lines.append(f"`confident_errors` = share of all images predicted wrongly with confidence "
                 f">= {rep['confident_threshold']}. `caught@k` = share of all errors among the k% least "
                 f"confident images. Ensemble (mean of the three temperature-scaled seeds), test split:")
    lines.append("")
    lines.append("| " + " | ".join(ens_row) + " |")
    lines.append("|" + "---|" * len(ens_row))
    lines.append("| " + " | ".join(_f(v) if isinstance(v, float) else str(v) for v in ens_row.values()) + " |")
    lines.append("")

    lines += [f"## Bootstrap 95% CIs, test split, seed 0 ({rep['bootstrap']} resamples)", ""]
    lines += ["| Quantity | 95% CI |", "|---|---|"]
    for k, v in ci.items():
        lines.append(f"| {k} | {_ci(v)} |")
    lines.append("")

    for title, esc in (("seed 0, temperature-scaled", esc_single), ("3-seed ensemble", esc_ens)):
        lines += [f"## Escalation, test split, {title}", ""]
        lines.append("| " + " | ".join(esc.columns) + " |")
        lines.append("|" + "---|" * len(esc.columns))
        for _, r in esc.iterrows():
            lines.append("| " + " | ".join(
                _f(v, 2) if isinstance(v, float) and not float(v).is_integer() else str(int(v)) for v in r) + " |")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    report(cfg)


def report(cfg):
    rep, out = cfg["report"], Path(cfg["output_dir"])
    raw, figs = out / "raw", Path(cfg["figures_dir"])
    figs.mkdir(parents=True, exist_ok=True)
    seeds = cfg["seeds"]
    runs = load(raw, seeds)
    info = json.loads((raw / "data.json").read_text())

    table, calibrated = per_seed_table(runs, rep)
    table.to_csv(out / "summary.csv", index=False)
    s0 = seeds[0]
    (lv, yv), (lt, yt) = runs[s0]["val"], runs[s0]["test"]
    t0 = fit_temperature(lv, yv)
    p_unc, p_cal = M.softmax(lt, 1.0), M.softmax(lt, t0)
    p_ens, y_ens, _, _ = ensemble(calibrated, runs)
    assert (y_ens == yt).all()

    ens_row = {"model": f"ensemble of {len(seeds)}", "split": "test"}
    ens_row.update(evaluate(p_ens, yt, rep))
    ci = bootstrap_main(p_unc, p_cal, p_ens, yt, rep)
    rates = sorted(set(rep["escalation_rates"]) | {0.4, 0.5})
    esc_single = escalation_table(p_cal, yt, rates)
    esc_ens = escalation_table(p_ens, yt, rates)
    write_markdown(out / "RESULTS.md", info, table, ci, esc_single, esc_ens, ens_row, rep)
    (out / "bootstrap_ci.json").write_text(json.dumps(ci, indent=2))

    _, c_cal, f_cal = scores(p_cal, yt)
    _, c_ens, f_ens = scores(p_ens, yt)
    curves = [(f"seed {s0}", (c_cal, f_cal), BLUE), (f"ensemble of {len(seeds)}", (c_ens, f_ens), ORANGE)]
    fig_reliability(p_unc, p_cal, yt, t0, rep["bins"], figs / "reliability_test.png")
    fig_risk_coverage(curves, c_cal, figs / "risk_coverage.png")
    fig_errors_caught(curves, figs / "errors_caught.png")
    fig_confidence(p_cal, yt, figs / "confidence_hist.png")
    fig_training(raw, seeds, figs / "training_curves.png")
    print((out / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
