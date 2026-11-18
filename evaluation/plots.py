"""
evaluation/plots.py -- The figures.

  cumulative_regret.png      the paper's Figure 1: running total of
                             (0.93 - reward), mean over runs, band = ±1 std
  instantaneous_regret.png   regret per round (= 1 - accuracy), smoothed over
                             a 10,000-round window: shows learning speed and
                             the jump + recovery at every drift
  drift_zoom.png             (non-stationary only) instantaneous regret in a
                             window around each drift, to compare adaptation

Each method keeps the same colour in every figure.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from evaluation.metrics import cumulative_regret, moving_avg, PAPER_REFERENCE

COLORS = {
    "Random": "#9a9890",
    "Banditron": "#2a78d6", "LinUCB": "#eb6834", "CTS": "#1baf7a",
    "NeuralBandit1": "#eda100", "NeuralBandit2": "#e87ba4", "NeuralBandit3": "#008300",
    "NeuralBandit1+clip10": "#6250d6", "NeuralBandit2+clip10": "#e34948",
    "NeuralBandit3+clip10": "#8c6d3a",
    # improvement (MC dropout) and its ablations
    "MCDropoutTS": "#0d366b", "Abl-FixedGamma": "#4a4a48", "Abl-AdaptiveGamma": "#8c6d3a",
    "Abl-WithIW": "#6250d6", "Abl-Dropout0.2": "#b4b2a7",
}
EXTRA = ["#4a4a48", "#0d366b", "#b4b2a7"]   # your new methods get these


def color_map(labels):
    cmap, i = {}, 0
    for n in labels:
        if n in COLORS:
            cmap[n] = COLORS[n]
        else:
            cmap[n] = EXTRA[i % len(EXTRA)]
            i += 1
    return cmap


def _style(ax):
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b4b2a7")
    ax.tick_params(colors="#55544f")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e3:,.0f}k"))


def _drifts(ax, drift, T):
    if drift:
        for d in range(drift, T, drift):
            ax.axvline(d, color="#8a8980", ls="--", lw=1)


def plot_cumulative_regret(data, title, path):
    cmap = color_map(data)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    T, drift = None, 0
    for n, (R, drift) in data.items():
        T = R.shape[1]
        step = max(1, T // 2000)
        cr = cumulative_regret(R)[:, ::step]
        t = np.arange(T)[::step] + 1
        ax.plot(t, cr.mean(0), color=cmap[n], lw=2, label=n)
        ax.fill_between(t, cr.mean(0) - cr.std(0), cr.mean(0) + cr.std(0),
                        color=cmap[n], alpha=0.15, lw=0)
    _drifts(ax, drift, T)
    _style(ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Cumulative regret (vs. {PAPER_REFERENCE:.0%} offline reference)")
    ax.set_title(title, loc="left", color="#1a1a19")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_instantaneous_regret(data, title, path, window=10_000):
    cmap = color_map(data)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    T, drift = None, 0
    for n, (R, drift) in data.items():
        T = R.shape[1]
        step = max(1, T // 2000)
        ir = np.stack([1 - moving_avg(r, window) for r in R]).mean(0)
        x = np.arange(len(ir)) + window
        ax.plot(x[::step], ir[::step], color=cmap[n], lw=2, label=n)
    _drifts(ax, drift, T)
    _style(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Instantaneous regret (moving {window:,}-round mean of 1 − reward)")
    ax.set_title(title, loc="left", color="#1a1a19")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drift_zoom(data, title, path, before=50_000, after=300_000, window=5_000):
    cmap = color_map(data)
    drift = next(iter(data.values()))[1]
    T = next(iter(data.values()))[0].shape[1]
    drifts = list(range(drift, T, drift))
    fig, axes = plt.subplots(1, len(drifts), figsize=(5 * len(drifts), 4.2), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], drifts):
        lo, hi = d - before, min(d + after, T)
        for n, (R, _) in data.items():
            ir = np.stack([1 - moving_avg(r[lo:hi], window) for r in R]).mean(0)
            x = np.arange(len(ir)) + window + lo - d
            ax.plot(x, ir, color=cmap[n], lw=2, label=n)
        ax.axvline(0, color="#8a8980", ls="--", lw=1)
        _style(ax)
        ax.set_title(f"Drift at round {d:,}", loc="left", color="#1a1a19", fontsize=10)
        ax.set_xlabel("Rounds since drift")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel(f"Instantaneous regret ({window:,}-round mean)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", color="#1a1a19")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
