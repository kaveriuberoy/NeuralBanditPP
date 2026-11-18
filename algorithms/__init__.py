"""
algorithms/__init__.py -- The registry: one place that lists every method.

`build(name, ...)` turns a name like "NeuralBandit2" into a ready-to-run
object.  To add YOUR improved method:
  1. write it in a new file in algorithms/ with select() and update(),
  2. add one line to REGISTRY below,
and every script (run_experiment.py, benchmark_cost.py, make_report.py) can
use it immediately.
"""

from algorithms.random_policy import RandomPolicy
from algorithms.linear import Banditron, LinUCB, CTS
from algorithms.neural_bandit import NeuralBandit1, NeuralBandit2, NeuralBandit3

REGISTRY = {
    "Random": RandomPolicy,
    "Banditron": Banditron,
    "LinUCB": LinUCB,
    "CTS": CTS,
    "NeuralBandit1": NeuralBandit1,
    "NeuralBandit2": NeuralBandit2,
    "NeuralBandit3": NeuralBandit3,
}


# --- Improvement (added after the reproduction was frozen as reproduction-v1) ---
# MCDropoutTS and its ablations: settings live in configs/improvement.py.
from algorithms.mc_dropout_bandit import MCDropoutBandit
from configs.improvement import VARIANTS as IMPROVEMENT_VARIANTS


def build(name, n_actions, n_features, rng, **kwargs):
    if name in IMPROVEMENT_VARIANTS:
        return MCDropoutBandit(n_actions, n_features, rng, **{**IMPROVEMENT_VARIANTS[name], **kwargs})
    return REGISTRY[name](n_actions, n_features, rng, **kwargs)
