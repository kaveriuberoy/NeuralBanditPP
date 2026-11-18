"""
make_report.py -- Turns everything in results/ into figures and one report.

Reads  results/<setting>__<label>.npz  (from run_experiment.py) and
results/cost.csv (from benchmark_cost.py, optional), then writes:

  figures/<setting>_cumulative_regret.png      paper's Figure 1
  figures/<setting>_instantaneous_regret.png
  figures/nonstationary_drift_zoom.png
  results/REPORT.md      tables for every metric on the professor's list,
                         paired significance tests against LinUCB, and the
                         PASS/FAIL reproduction check

  python make_report.py
  python make_report.py --baseline NeuralBandit2   # test your method against NB2
"""

import argparse
import csv
import glob
import os

import numpy as np

from evaluation import metrics as M
from evaluation.stats import mean_ci, paired_test, fmt
from evaluation.plots import plot_cumulative_regret, plot_instantaneous_regret, plot_drift_zoom
from evaluation.reproduction_check import check, to_markdown

ORDER = ["Random", "Banditron", "LinUCB", "CTS", "NeuralBandit1", "NeuralBandit2", "NeuralBandit3"]


def load(results_dir, setting):
    data = {}
    for f in glob.glob(os.path.join(results_dir, f"{setting}__*.npz")):
        label = os.path.basename(f).split("__", 1)[1][:-4]
        d = np.load(f)
        data[label] = (d["rewards"].astype(np.float32), int(d["drift_every"]))
    key = lambda n: (ORDER.index(n.split("+")[0]) if n.split("+")[0] in ORDER else 99, n)
    return {k: data[k] for k in sorted(data, key=key)}


def summary_table(data, target, baseline):
    head = ["Method", "Runs", "Cum. regret (vs 93%)", "Cum. regret (vs oracle)", "Cum. reward",
            "Accuracy, last 100k", "Inst. regret, last 10k", f"Rounds to {target:.0%} acc."]
    drift = next(iter(data.values()))[1]
    T = next(iter(data.values()))[0].shape[1]
    n_drifts = len(range(drift, T, drift)) if drift else 0
    head += [f"Recovery after drift {k+1}" for k in range(n_drifts)]
    head += [f"Δ regret vs {baseline} (p)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    base = M.cumulative_regret(data[baseline][0])[:, -1] if baseline in data else None
    for n, (R, _) in data.items():
        cr = M.cumulative_regret(R)[:, -1]
        row = [n, str(len(R)),
               fmt(*mean_ci(cr)),
               fmt(*mean_ci(M.cumulative_regret(R, 1.0)[:, -1])),
               fmt(*mean_ci(R.sum(axis=1))),
               fmt(*[100 * v for v in mean_ci(M.final_accuracy(R))], 1) + "%",
               fmt(*mean_ci(1 - R[:, -10_000:].mean(axis=1)), 3),
               fmt(*mean_ci([M.rounds_to_target(r, target, horizon=drift or None) for r in R]))]
        if n_drifts:
            ad = np.array([M.adaptation_times(r, drift) for r in R])
            row += [fmt(*mean_ci(ad[:, k])) if np.isfinite(ad[:, k]).any() else "never"
                    for k in range(n_drifts)]
        if base is not None and n != baseline and len(base) == len(cr):
            t = paired_test(cr, base)
            row.append(f"{t['mean_diff']:+,.0f} (p={t['p_value']:.3f})")
        else:
            row.append("—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def cost_table(path):
    if not os.path.exists(path):
        return "_No cost benchmark yet — run `python benchmark_cost.py`._"
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    cols = [("algorithm", "Method", "{}"), ("select_us_mean", "Inference µs/round", "{:,.0f}"),
            ("update_us_mean", "Training µs/round", "{:,.0f}"),
            ("latency_p50_us", "Latency p50 µs", "{:,.0f}"), ("latency_p95_us", "Latency p95 µs", "{:,.0f}"),
            ("rounds_per_sec", "Rounds/s", "{:,.0f}"), ("n_params", "Parameters", "{:,.0f}"),
            ("state_kb", "Model memory KB", "{:,.0f}"), ("peak_kb", "Peak alloc. KB", "{:,.0f}")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(
            f.format(r[k]) if k == "algorithm" else f.format(float(r[k])) for k, _, f in cols) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--baseline", default="LinUCB")
    p.add_argument("--prefix", default="", help='e.g. "synthetic_" to report the fake-data runs')
    p.add_argument("--target", type=float, default=0.65, help="accuracy for the sample-efficiency metric")
    args = p.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    report = ["# NeuralBandit++ — results report", ""]
    loaded = {}
    for kind in ("stationary", "nonstationary"):
        setting = args.prefix + kind
        data = load(args.results, setting)
        if not data:
            continue
        loaded[kind] = data
        T = next(iter(data.values()))[0].shape[1]
        title = f"Forest Cover Type, {kind} ({T:,} rounds)"
        # figures: main methods + their +clip10 versions (all variants stay in the tables)
        main = {k: v for k, v in data.items() if "+" not in k or k.endswith("+clip10")}
        plot_cumulative_regret(main, title, os.path.join(args.figures, f"{setting}_cumulative_regret.png"))
        plot_instantaneous_regret(main, title, os.path.join(args.figures, f"{setting}_instantaneous_regret.png"))
        if kind == "nonstationary":
            plot_drift_zoom(main, "Adaptation after each drift",
                            os.path.join(args.figures, "nonstationary_drift_zoom.png"))
        report += [f"## {setting.capitalize()}", "",
                   f"![]({os.path.relpath(args.figures, args.results)}/{setting}_cumulative_regret.png)", "",
                   "Values are mean ± 95% confidence interval over runs. "
                   f"Last column: paired t-test of final cumulative regret against {args.baseline} "
                   "(negative = lower regret = better).", "",
                   summary_table(data, args.target, args.baseline), ""]

    report += ["## Reproduction check (paper's Figure 1 claims)", "",
               to_markdown(check(loaded.get("stationary"), loaded.get("nonstationary"))), ""]
    variants = sorted({"+" + k.split("+", 1)[1] for d in loaded.values() for k in d
                       if k.startswith("NeuralBandit2+")})
    for v in variants:
        report += [f"### Same checks with the `{v}` variant standing in for NeuralBandit2/3", "",
                   to_markdown(check(loaded.get("stationary"), loaded.get("nonstationary"), v)), ""]
    report += ["## Cost: inference, training, latency, memory", "",
               cost_table(os.path.join(args.results, "cost.csv")), ""]
    path = os.path.join(args.results, "REPORT.md")
    with open(path, "w") as fh:
        fh.write("\n".join(report))
    print("\n".join(report))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
