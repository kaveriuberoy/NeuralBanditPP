"""
evaluation/metrics.py -- Every performance number, computed from saved rewards.

Input everywhere: R, an array (runs x T) of 0/1 rewards, one row per run.
Saving raw rewards means any metric can be added later without re-running.

  cumulative_reward    running total of rewards                (higher = better)
  cumulative_regret    running total of (reference - reward)   (lower = better)
                       reference = 0.93 reproduces the paper's Figure 1
                       (an offline classifier that is right 93% of the time);
                       reference = 1.0 is the textbook oracle regret.
  instantaneous_regret regret per round, smoothed over a moving window
                       = 1 - moving accuracy                    (lower = better)
  final_accuracy       accuracy over the last 100,000 rounds -- the
                       "% of classification" the paper quotes
  adaptation_times     rounds after each drift until moving accuracy is back
                       to 95% of its pre-drift level             (lower = faster)
  rounds_to_target     sample efficiency: rounds until moving accuracy first
                       reaches a target (e.g. 65%)               (lower = better)
  regret_between       regret accumulated in a time slice, e.g. after a drift
"""

import numpy as np

PAPER_REFERENCE = 0.93


def moving_avg(r, w):
    """Mean of r[i : i+w] for every i (fast, via cumulative sums)."""
    c = np.cumsum(np.insert(np.asarray(r, dtype=float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


def cumulative_reward(R):
    return np.cumsum(R, axis=1, dtype=np.float64)


def cumulative_regret(R, reference=PAPER_REFERENCE):
    return np.cumsum(reference - R, axis=1, dtype=np.float64)   # float64: 1.5M-term sums


def instantaneous_regret(R, window=10_000):
    return np.stack([1.0 - moving_avg(r, window) for r in R])


def final_accuracy(R, last=100_000):
    return R[:, -last:].mean(axis=1)


def regret_between(R, start, end=None, reference=1.0):
    return (reference - R[:, start:end]).sum(axis=1)


def adaptation_times(r, drift_every, window=10_000, pre=50_000, frac=0.95):
    """For ONE run. Returns a list, one entry per drift (NaN = never recovered)."""
    ma = moving_avg(r, window)
    out = []
    for d in range(drift_every, len(r), drift_every):
        level = r[d - pre:d].mean()
        seg = ma[d:min(d + drift_every - window, len(ma))]
        hit = np.flatnonzero(seg >= frac * level)
        out.append(float(hit[0] + window) if len(hit) else np.nan)
    return out


def rounds_to_target(r, target, window=10_000, horizon=None):
    """For ONE run. First round at which the moving accuracy reaches `target`
    (searching only the first `horizon` rounds, e.g. before the first drift)."""
    ma = moving_avg(r[:horizon], window)
    hit = np.flatnonzero(ma >= target)
    return float(hit[0] + window) if len(hit) else np.nan
