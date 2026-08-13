"""Report figures.

One shared theme so every figure in the report reads as a single system:
recessive chrome, thin marks, a legend whenever more than one series is drawn,
and a categorical palette validated for colour-vision deficiency (adjacent-pair
ΔE ≥ 8 in OKLab, normal-vision ΔE ≥ 15). At most three categorical series appear
in any figure, which is the all-pairs-safe limit for this palette.

Importing this module has no side effects on the global matplotlib state; the
theme is applied per figure through a context manager.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

# Categorical slots 1-3 — the all-pairs-validated subset.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
SEQUENTIAL = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95")
STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

_RC: dict[str, Any] = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "600",
    "axes.titlecolor": INK_PRIMARY,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 10,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRIDLINE,
    "grid.linewidth": 0.7,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK_SECONDARY,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "figure.dpi": 150,
}


@contextmanager
def theme() -> Iterator[None]:
    with plt.rc_context(_RC):  # type: ignore[arg-type]
        yield


def _finish(ax: plt.Axes, *, spines: Sequence[str] = ("left", "bottom")) -> None:
    for name, spine in ax.spines.items():
        spine.set_visible(name in spines)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def roc_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    aucs: dict[str, float],
    path: Path,
    title: str = "Discriminatory power on the held-out test fold",
) -> Path:
    """ROC for each model family. One axis, one line per model."""
    with theme():
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        ax.plot([0, 1], [0, 1], color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        for i, (name, (fpr, tpr)) in enumerate(curves.items()):
            colour = SERIES[i % len(SERIES)]
            ax.plot(fpr, tpr, color=colour, label=f"{name} (AUC {aucs[name]:.3f})", zorder=2 + i)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right")
        _finish(ax)
        return _save(fig, path)


def ks_curve(y_true: np.ndarray, y_score: np.ndarray, path: Path, model_name: str) -> Path:
    """Cumulative distributions of defaulters vs non-defaulters, with the KS gap."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    gaps = tpr - fpr
    best = int(np.argmax(gaps))
    with theme():
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.plot(thresholds, tpr, color=SERIES[0], label="Defaulters captured")
        ax.plot(thresholds, fpr, color=SERIES[1], label="Non-defaulters declined")
        ax.vlines(
            thresholds[best],
            fpr[best],
            tpr[best],
            color=INK_SECONDARY,
            linewidth=1.4,
            linestyle=(0, (2, 2)),
        )
        ax.annotate(
            f"KS = {gaps[best]:.3f}",
            xy=(thresholds[best], (tpr[best] + fpr[best]) / 2),
            xytext=(8, 0),
            textcoords="offset points",
            color=INK_PRIMARY,
            fontsize=9,
            va="center",
        )
        ax.set_xlim(min(1.0, float(np.nanmax(thresholds[np.isfinite(thresholds)]))), 0)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Probability-of-default cut-off")
        ax.set_ylabel("Cumulative share of group")
        ax.set_title(f"Kolmogorov-Smirnov separation — {model_name}", loc="left")
        ax.legend(loc="lower right")
        _finish(ax)
        return _save(fig, path)


def calibration_curve(rows: list[dict[str, float]], path: Path, model_name: str) -> Path:
    """Predicted vs observed default rate. Points on the diagonal are calibrated."""
    predicted = [r["mean_predicted"] for r in rows]
    observed = [r["observed"] for r in rows]
    top = max(max(predicted, default=0.1), max(observed, default=0.1)) * 1.08
    with theme():
        fig, ax = plt.subplots(figsize=(5.4, 5.0))
        ax.plot([0, top], [0, top], color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.plot(predicted, observed, color=SERIES[0], marker="o", markersize=6, zorder=3)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("Mean predicted probability of default")
        ax.set_ylabel("Observed default rate")
        ax.set_title(f"Calibration — {model_name}", loc="left")
        _finish(ax)
        return _save(fig, path)


def global_importance(ranking: list[tuple[str, float]], labels: dict[str, str], path: Path) -> Path:
    """Mean absolute SHAP per feature — magnitude, so one hue, dark to light."""
    # barh draws bottom-up, so reversing puts the largest value at the top.
    ranking = ranking[::-1]
    names = [labels.get(name, name) for name, _ in ranking]
    values = [value for _, value in ranking]
    # Sequential encoding of magnitude: light at the small end, dark at the
    # large end. The list is ascending, so the ramp index rises with it.
    ramp = [
        SEQUENTIAL[min(len(SEQUENTIAL) - 1, 1 + int(i / max(len(values) - 1, 1) * 4))]
        for i in range(len(values))
    ]

    with theme():
        fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(values) + 1.6))
        bars = ax.barh(names, values, color=ramp, height=0.62, zorder=2)
        span = max(values) if values else 1.0
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.4f}",
                xy=(value + span * 0.012, bar.get_y() + bar.get_height() / 2),
                va="center",
                fontsize=8.5,
                color=INK_SECONDARY,
            )
        ax.set_xlim(0, span * 1.16)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Global feature importance", loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        _finish(ax, spines=("bottom",))
        return _save(fig, path)


def fairness_comparison(
    dimensions: list[str],
    before: list[float],
    after: list[float] | None,
    floor: float,
    path: Path,
) -> Path:
    """Disparate impact by dimension, before and after mitigation."""
    x = np.arange(len(dimensions), dtype=float)
    paired = after is not None
    width = 0.34 if paired else 0.5

    with theme():
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        offset = width / 2 + 0.01 if paired else 0.0
        ax.bar(
            x - offset, before, width=width, color=SERIES[0], label="Before mitigation", zorder=2
        )
        if paired and after is not None:
            ax.bar(
                x + offset, after, width=width, color=SERIES[2], label="After mitigation", zorder=2
            )
        # The floor is labelled in the legend rather than annotated on the line:
        # a threshold line spans the full width, so any in-plot label lands on
        # top of a bar for some data. The legend also satisfies the rule that a
        # status colour never carries meaning without an accompanying label.
        ax.axhline(
            floor,
            color=STATUS_CRITICAL,
            linewidth=1.4,
            linestyle=(0, (3, 2)),
            zorder=3,
            label=f"Four-fifths floor ({floor:.2f})",
        )
        for xs, values in ((x - offset, before), (x + offset, after or [])):
            for xi, value in zip(xs, values, strict=False):
                ax.annotate(
                    f"{value:.2f}",
                    xy=(xi, value),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color=INK_SECONDARY,
                )
        ax.set_xticks(x, dimensions)
        ax.set_ylim(0, max(1.15, max([*before, *(after or [0.0])]) * 1.26))
        ax.set_ylabel("Disparate impact ratio")
        ax.set_title("Fairness audit by protected dimension", loc="left")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", ncol=3, columnspacing=1.4)
        _finish(ax)
        return _save(fig, path)


def score_distribution(scores: np.ndarray, defaults: np.ndarray, path: Path) -> Path:
    """Score histogram split by realised outcome."""
    bins = np.linspace(float(scores.min()), float(scores.max()), 41)
    with theme():
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.hist(
            scores[defaults == 0],
            bins=bins,  # type: ignore[arg-type]
            color=SERIES[0],
            alpha=0.85,
            label="Repaid",
            density=True,
            zorder=2,
        )
        ax.hist(
            scores[defaults == 1],
            bins=bins,  # type: ignore[arg-type]
            color=SERIES[1],
            alpha=0.72,
            label="Defaulted",
            density=True,
            zorder=3,
        )
        ax.set_xlabel("Behavioural credit score")
        ax.set_ylabel("Density")
        ax.set_title("Score distribution by realised outcome", loc="left")
        ax.legend(loc="upper left")
        ax.grid(axis="x", visible=False)
        _finish(ax)
        return _save(fig, path)


def decile_lift(rows: list[dict[str, float]], path: Path) -> Path:
    """Observed default rate by risk band — the credit committee's view."""
    bands = [f"{int(r['band'])}" for r in rows]
    rates = [r["default_rate"] * 100 for r in rows]
    ramp = [
        SEQUENTIAL[min(len(SEQUENTIAL) - 1, 5 - int(i / max(len(rows) - 1, 1) * 4))]
        for i in range(len(rows))
    ]
    with theme():
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.bar(bands, rates, color=ramp, width=0.66, zorder=2)
        for band, rate in zip(bands, rates, strict=True):
            ax.annotate(
                f"{rate:.1f}%",
                xy=(band, rate),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=INK_SECONDARY,
            )
        ax.set_xlabel("Risk band (1 = highest predicted risk)")
        ax.set_ylabel("Observed default rate (%)")
        ax.set_ylim(0, max(rates) * 1.2 if rates else 1.0)
        ax.set_title("Risk-band separation on the test fold", loc="left")
        ax.grid(axis="x", visible=False)
        _finish(ax)
        return _save(fig, path)


def local_waterfall(
    contributions: list[tuple[str, float]], base_value: float, path: Path, title: str
) -> Path:
    """Per-applicant contribution breakdown, strongest pull first."""
    contributions = sorted(contributions, key=lambda kv: abs(kv[1]))
    names = [name for name, _ in contributions]
    values = [value for _, value in contributions]
    colours = [STATUS_CRITICAL if v > 0 else SERIES[0] for v in values]

    with theme():
        fig, ax = plt.subplots(figsize=(7.0, 0.4 * len(values) + 1.8))
        ax.barh(names, values, color=colours, height=0.6, zorder=2)
        ax.axvline(0.0, color=BASELINE, linewidth=1.0)
        span = max(abs(v) for v in values) if values else 1.0
        for name, value in zip(names, values, strict=True):
            ax.annotate(
                f"{value:+.4f}",
                xy=(value + np.sign(value) * span * 0.03, name),
                va="center",
                ha="left" if value > 0 else "right",
                fontsize=8.5,
                color=INK_SECONDARY,
            )
        ax.set_xlim(-span * 1.45, span * 1.45)
        ax.set_xlabel("SHAP contribution  (right = raises risk, left = lowers risk)")
        ax.set_title(f"{title}\nBase value {base_value:+.4f}", loc="left", fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        _finish(ax, spines=("bottom",))
        return _save(fig, path)
