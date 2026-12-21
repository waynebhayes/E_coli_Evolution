"""Side-by-side held-out scatter panels from prediction CSV files.

Each CSV must contain 'actual' and 'predicted' columns. If it also
contains a 'set' column, rows with set == "test" are used as the
held-out data and rows with set == "train" are optionally shown.

# Usage:
python3 multi_plot.py \
    --title "<HEADER TITLE>" \
    --out <PATH & TITLE OF NEW PNG FILE>
    --panel "<SINGLE PLOT TITLE>=<PATH TO CSV>" \
    --panel "<SINGLE PLOT TITLE>=<PATH TO CSV>" 

==================
    Arguments
==================
required:
--title: title of the entire plot
--out: where to save the plot, e.g. "./plots/multi_plots/bilinear_gd_vs_als.png
--panel: the title of a subplot and the path to its csv file, separated by an '='.
    - e.g. --panel "Bi-Encoder=temp/bi_encoder_results.csv"
    - Specify as many times as there are subplots

optional:
--one-row: force the plot to take up only one row, putting all panels side-by-side
    - This is not advised for plots with more than 4 or 5 panels.
    - When --one-row is not used, each row has no more than 3 panels.
--no-train: don't plot training data, only plot test data
--show: display the figure in a new window after saving it


================
    Examples:
================
1. Comparing results 2 models trained with main.py
```
python multi_plot.py \
    --title "Bilinear vs Bi-Encoder on Full Dataset" \
    --out plots/multi_plot/bilinear_gd_vs_bi_encoder.png \
    --panel "Bilinear=outputs/bi_encoder/2_traits/all/mse/0/predictions.csv" \
    --panel "Bi-Encoder=outputs/bilinear_gd/2_traits/all/mse/0/predictions.csv"
```

2. Comparing results of all models trained with run_many.py
```
python multi_plot.py \
    --out plots/multi_plot/all_models_2_traits.png \
    --title "All Models with 2 Traits on Full Dataset" \
    --panel "Mean Predictor=./outputs/experiments/0/predict_mean/2_traits/all/mape/predictions.csv" \
    --panel "Bilinear ALS=./outputs/experiments/0/bilinear_als/2_traits/all/mape/predictions.csv" \
    --panel "Bilinear GD=./outputs/experiments/0/bilinear_gd/2_traits/all/mape/predictions.csv" \
    --panel "Bi-Encoder=./outputs/experiments/0/bi_encoder/2_traits/all/mape/predictions.csv" \
    --panel "Bilinear Piecewise=./outputs/experiments/0/bilinear_piecewise/2_traits/all/mape/predictions.csv" \
    --panel "Bi-Piecewise=./outputs/experiments/0/bi_piecewise/2_traits/all/mape/predictions.csv"
```
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter
import numpy as np
import pandas as pd


LIM = (0.05, 2)
TITLE_SIZE = 20
MODEL_SIZE = 15
RUN_SETTINGS_SIZE = 11
AXIS_SIZE = 12
OTHER_SIZE = 11

def main():
    parser = argparse.ArgumentParser(
        description="Create side-by-side prediction scatter plots."
    )
    parser.add_argument(
        "--panel",
        action="append",
        required=True,
        help='"Label=path/to/predictions.csv" (repeat for each model)',
    )
    parser.add_argument("--out", required=True, help="Output image path")
    parser.add_argument("--title", required=True, help="Title of the entire plot")
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Don't plot training predictions - only plot test predictions",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure after saving it",
    )
    parser.add_argument(
        "--one-row",
        action="store_true",
        help="Force all panels onto a single row"
    )
    args = parser.parse_args()
    panels = [parse_panel(panel) for panel in args.panel]
    one_row = args.one_row
    if args.one_row and len(panels) > 5:
        print(f"Warning: There are {len(panels)} panels and --one-row is set.")
        ans = input("Are you sure you want them all on one row?(y/n)\n")
        if ans.lower() not in ("y", "yes"):
            one_row = False

    plot_scatter_panels(
        panels,
        out=args.out,
        title=args.title,
        one_row=one_row,
        show_train=not args.no_train,
        show=args.show,
    )

class OneDecimalScalarFormatter(ScalarFormatter):
    def _set_format(self):
        self.format = "%1.1f"


def load_split(path):
    """Return (held-out rows, training rows or None) from a prediction CSV."""
    predictions = pd.read_csv(path)
    required = {"actual", "predicted"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")
    if "set" not in predictions.columns:
        return predictions, None
    train = predictions[predictions["set"] == "train"]
    test = predictions[predictions["set"] == "test"]
    return test, (train if len(train) else None)


def calculate_metrics(actual, predicted):
    """Calculate correlation, within-1.5x fraction, and absolute errors."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ok = predicted > 0
    ratio = np.where(
        ok,
        np.maximum(predicted, actual)
        / np.where(ok, np.minimum(predicted, actual), 1),
        np.inf,
    )
    slow = actual < 0.25
    absolute_error = np.abs(predicted - actual)
    return {
        "r": float(np.corrcoef(actual, predicted)[0, 1]),
        "within": float((ratio <= 1.5).mean()),
        "mae": float(absolute_error.mean()),
        "slow_mae": float(absolute_error[slow].mean()) if slow.any() else float("nan"),
        "n": len(actual),
        "n_slow": int(slow.sum()),
    }


def plot_reference_lines(ax):
    """Add the identity and 1.5x reference lines and configure log axes."""
    ax.plot(LIM, LIM, "k-", lw=1)
    ax.plot(LIM, [value * 1.5 for value in LIM], "--", c="gray", lw=0.8)
    ax.plot(LIM, [value / 1.5 for value in LIM], "--", c="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(LIM)
    ax.set_ylim(LIM)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(OneDecimalScalarFormatter())
    ax.yaxis.set_major_formatter(OneDecimalScalarFormatter())
    ax.set_xlabel("Actual growth rate (per hour)", fontsize=AXIS_SIZE)
    ax.set_ylabel("Predicted growth rate (per hour)", fontsize=AXIS_SIZE)


def plot_panel(ax, label, test, train=None, show_train=False):
    """Draw one actual-vs-predicted panel and print its held-out metrics."""
    actual = test["actual"].to_numpy(dtype=float)
    predicted = test["predicted"].to_numpy(dtype=float)
    metrics = calculate_metrics(actual, predicted)
    print(
        f"{label:<34} n={metrics['n']} r={metrics['r']:.3f} "
        f"within1.5x={metrics['within']:.1%} MAE={metrics['mae']:.3f} "
        f"slowMAE={metrics['slow_mae']:.3f} (n slow {metrics['n_slow']})"
    )
    show_training = show_train and train is not None
    if show_training:
        ax.scatter(
            train["actual"],
            np.clip(train["predicted"], LIM[0], None),
            s=10,
            c="#1f77b4",
            alpha=0.25,
            zorder=2,
            label=f"Train (n={len(train):,})",
        )
        ax.scatter(
            actual,
            np.clip(predicted, LIM[0], None),
            s=18,
            c="#d62728",
            alpha=0.45,
            zorder=3,
            label=f"Test (n={len(test)})",
        )
        ax.legend(fontsize=OTHER_SIZE, frameon=True)
        train_r = float(np.corrcoef(
            train["actual"].to_numpy(dtype=float),
            train["predicted"].to_numpy(dtype=float),
        )[0, 1])
        subtitle = (
            f"Test r = {metrics['r']:.2f}, "
            f"Within 1.5x: {metrics['within']:.0%} "
            f"(Train r = {train_r:.2f})"
        )
        ax.set_title(label, fontsize=MODEL_SIZE, pad=25)
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=RUN_SETTINGS_SIZE,
        )
    else:
        ax.scatter(
            actual,
            np.clip(predicted, LIM[0], None),
            s=14,
            c="#1f77b4",
            alpha=0.7,
        )
        ax.set_title(
            f"{label}\nr = {metrics['r']:.2f}, "
            f"within 1.5x: {metrics['within']:.0%}",
            fontsize=TITLE_SIZE,
        )
    plot_reference_lines(ax)


def parse_panel(panel):
    """Parse a command-line panel argument in ``Label=path.csv`` form."""
    if "=" not in panel:
        raise argparse.ArgumentTypeError(
            f"Invalid panel {panel!r}; expected LABEL=path/to/predictions.csv"
        )
    label, path = panel.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            f"Invalid panel {panel!r}; both label and path are required"
        )
    return label.strip(), path.strip()


def plot_scatter_panels(panels, out, title="Held-out samples",
                        one_row=False, show_train=False, show=False,):
    """Create and save a horizontal row of scatter panels.

    Parameters
    ----------
    panels : sequence of (label, csv_path) pairs
        Each CSV contains ``actual`` and ``predicted`` columns, and may
        contain a ``set`` column with ``train`` and ``test`` values.
    out : str or Path
        Output image path.
    title : str
        Figure-level title.
    one_row : bool
        Whether to force the plot to have all panels on the same row.
    show_train : bool
        Whether to draw training rows when available.
    show : bool
        Whether to display the figure after saving.
    """
    if not panels:
        raise ValueError("At least one panel is required")
    ncols = len(panels) if one_row else min(len(panels), 3)
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 4.6 * nrows),
        squeeze=False,
    )
    try:
        for ax, (label, path) in zip(axes.flat, panels):
            test, train = load_split(path)
            if test.empty:
                raise ValueError(f"{path} contains no held-out rows")
            plot_panel(ax, label, test, train=train, show_train=show_train)
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(title, fontsize=TITLE_SIZE)
        fig.tight_layout(rect=[0, 0, 1, 1])
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"wrote {out_path}")
        if show:
            plt.show()
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()