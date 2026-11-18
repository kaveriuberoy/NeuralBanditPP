"""
benchmark_cost.py -- Measures inference/training cost, latency and memory.

Runs each algorithm for a short stretch (default 2,000 warm-up + 20,000 timed
rounds) one at a time, so that timings are not disturbed by other jobs,
and writes  results/cost.csv.  See evaluation/cost.py for what each column means.

  python benchmark_cost.py --data covtype.data.gz
  python benchmark_cost.py --data covtype.data.gz --algos NeuralBandit2 --clip_iw 10 --tag clip10
"""

import argparse
import csv
import os

import numpy as np

from algorithms import REGISTRY, build
from data.covertype import load_covertype, make_synthetic, N_FEATURES, N_ACTIONS
from nonstationary.stream import BanditStream
from evaluation.cost import measure
from run_experiment import algo_kwargs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--algos", nargs="+", default=list(REGISTRY))
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--clip_iw", type=float, default=None)
    p.add_argument("--use_bias", action="store_true",
                   help="add bias terms to the networks (paper: none)")
    p.add_argument("--update_rule", default="played", choices=["played", "greedy_only"])
    p.add_argument("--nb3_exp3_reward", default="reward", choices=["reward", "accuracy"])
    p.add_argument("--tag", default="")
    # same defaults as run_experiment.py
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--gamma_model", type=float, default=0.1)
    p.add_argument("--gamma_banditron", type=float, default=0.005)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--v", type=float, default=0.1)
    p.add_argument("--nb1_hidden", type=int, default=25)
    p.add_argument("--nb1_lr", type=float, default=0.1)
    p.add_argument("--out", default="results/cost.csv")
    args = p.parse_args()

    X_idx, y = make_synthetic() if args.synthetic else load_covertype(args.data)
    rows = []
    if os.path.exists(args.out):                       # keep earlier rows
        with open(args.out) as fh:
            rows = list(csv.DictReader(fh))
    for name in args.algos:
        label = name + (f"+{args.tag}" if args.tag else "")
        algo = build(name, N_ACTIONS, N_FEATURES, np.random.default_rng(0), **algo_kwargs(name, args))
        res = measure(algo, BanditStream(X_idx, y, N_ACTIONS, seed=0), steps=args.steps)
        print(f"{label:22s} " + "  ".join(f"{k}={v:,.1f}" for k, v in res.items()))
        rows = [r for r in rows if r["algorithm"] != label] + [dict(algorithm=label, **res)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
