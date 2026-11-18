"""
run_experiment.py -- Plays every algorithm on the data stream and saves the rewards.

For each (algorithm, run):
  1. make a stream that starts at a random row (seed = run number, so run i
     of every algorithm sees the same data in the same order -> paired runs),
  2. play T rounds: context -> select -> reward (1 if right) -> update,
  3. keep the 0/1 reward of every round.

Saved as  results/<setting>__<label>.npz  (a runs x T array of rewards).
<label> is the algorithm name, plus "+<tag>" if you pass --tag.

Examples
  python run_experiment.py --synthetic --steps 50000 --runs 2           # code check
  python run_experiment.py --data covtype.data.gz --runs 10             # paper, stationary (2.5M rounds)
  python run_experiment.py --data covtype.data.gz --runs 10 --nonstationary
  python run_experiment.py --data covtype.data.gz --runs 10 --algos NeuralBandit2 \\
         --clip_iw 10 --tag clip10                                      # capped variant
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from algorithms import REGISTRY, IMPROVEMENT_VARIANTS, build
from data.covertype import load_covertype, make_synthetic, N_FEATURES, N_ACTIONS
from nonstationary.stream import BanditStream

_DATA = None


def _init_worker(args):
    global _DATA
    _DATA = make_synthetic() if args.synthetic else load_covertype(args.data)


def algo_kwargs(name, args):
    """Hyper-parameters. gamma and gamma_model are the paper's; the rest are ours."""
    if name == "Banditron":
        return dict(gamma=args.gamma_banditron)
    if name == "LinUCB":
        return dict(alpha=args.alpha)
    if name == "CTS":
        return dict(v=args.v)
    if name == "NeuralBandit1":
        return dict(gamma=args.gamma, hidden=args.nb1_hidden, lr=args.nb1_lr, clip_iw=args.clip_iw,
                    update_rule=args.update_rule, use_bias=args.use_bias)
    if name == "NeuralBandit2":
        return dict(gamma=args.gamma, gamma_model=args.gamma_model, clip_iw=args.clip_iw,
                    update_rule=args.update_rule, use_bias=args.use_bias)
    if name == "NeuralBandit3":
        return dict(gamma=args.gamma, gamma_model=args.gamma_model, clip_iw=args.clip_iw,
                    update_rule=args.update_rule, exp3_reward=args.nb3_exp3_reward,
                    use_bias=args.use_bias)
    return {}   # your new methods: add their settings here


def run_one(job):
    name, run, args = job
    X_idx, y = _DATA
    stream = BanditStream(X_idx, y, N_ACTIONS, args.nonstationary, args.drift_every, seed=run)
    algo = build(name, N_ACTIONS, N_FEATURES, np.random.default_rng(1000 + run), **algo_kwargs(name, args))
    rewards = np.zeros(args.steps, dtype=np.uint8)
    t0 = time.time()
    for t in range(args.steps):
        x = stream.context(t)
        a = algo.select(x)
        r = 1 if a == stream.correct_action(t) else 0
        algo.update(x, a, r)
        rewards[t] = r
    print(f"  {name:14s} run {run}: acc={rewards.mean():.3f} "
          f"last-100k={rewards[-100_000:].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
    return name, run, rewards


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="covtype.data(.gz) or a CSV copy; default: sklearn download")
    p.add_argument("--synthetic", action="store_true")
    # default = the six curves of the paper's Figure 1 (NeuralBandit1 is not plotted there)
    p.add_argument("--algos", nargs="+",
                   default=["Random", "Banditron", "LinUCB", "CTS", "NeuralBandit2", "NeuralBandit3"])
    p.add_argument("--steps", type=int, default=2_500_000, help="paper's Figure 1: 2.5M rounds")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--nonstationary", action="store_true")
    p.add_argument("--drift_every", type=int, default=500_000)
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--gamma_model", type=float, default=0.1)
    p.add_argument("--gamma_banditron", type=float, default=0.005)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--v", type=float, default=0.1)
    p.add_argument("--nb1_hidden", type=int, default=25)
    p.add_argument("--nb1_lr", type=float, default=0.1)
    p.add_argument("--clip_iw", type=float, default=None)
    p.add_argument("--use_bias", action="store_true",
                   help="add bias terms to the networks (paper: none)")
    p.add_argument("--update_rule", default="played", choices=["played", "greedy_only"],
                   help="played = Algorithm 1; greedy_only = eq. (1) taken literally")
    p.add_argument("--nb3_exp3_reward", default="reward", choices=["reward", "accuracy"])
    p.add_argument("--tag", default="")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="results")
    args = p.parse_args()

    setting = ("synthetic_" if args.synthetic else "") + \
              ("nonstationary" if args.nonstationary else "stationary")
    os.makedirs(args.out, exist_ok=True)
    if not args.synthetic:
        load_covertype(args.data)          # build the cache once, before forking

    jobs = [(a, r, args) for a in args.algos for r in range(args.runs)]
    print(f"{len(jobs)} jobs x {args.steps:,} rounds  [{setting}]")
    results = {a: [None] * args.runs for a in args.algos}
    with Pool(args.workers, initializer=_init_worker, initargs=(args,)) as pool:
        for name, run, rew in pool.imap_unordered(run_one, jobs):
            results[name][run] = rew
    for name, runs in results.items():
        label = name + (f"+{args.tag}" if args.tag else "")
        path = os.path.join(args.out, f"{setting}__{label}.npz")
        np.savez_compressed(path, rewards=np.stack(runs),
                            drift_every=args.drift_every if args.nonstationary else 0)
        print("saved", path)


if __name__ == "__main__":
    main()
