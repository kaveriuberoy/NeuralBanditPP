"""
evaluation/stats.py -- Is a difference real, or just luck?

Each method is run several times (different random start position and
random seed).  Run i of every method uses the SAME start position, so runs
are naturally paired: run 3 of LinUCB and run 3 of NeuralBandit2 saw exactly
the same data in the same order.  A paired test removes the luck of "which
part of the data did this run start in", so it detects real differences
with fewer runs.

  mean_ci(x)          mean and 95% confidence interval (t-distribution)
  paired_test(a, b)   paired t-test on per-run values; returns mean
                      difference, its 95% CI and the p-value.
                      p < 0.05 -> conventionally "significant".
                      With only 3 runs, treat p-values as rough guidance.
"""

import numpy as np
from scipy import stats


def mean_ci(x, conf=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan
    half = stats.t.ppf((1 + conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(half)


def paired_test(a, b, conf=0.95):
    """Compare per-run values a vs b (same length, same run order)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    mean, half = mean_ci(d, conf)
    p = float(stats.ttest_rel(a, b).pvalue) if len(d) > 1 and d.std() > 0 else np.nan
    return dict(mean_diff=mean, ci_half=half, p_value=p)


def fmt(mean, half, digits=0):
    if np.isnan(mean):
        return "n/a"
    if np.isnan(half):
        return f"{mean:,.{digits}f}"
    return f"{mean:,.{digits}f} ± {half:,.{digits}f}"
