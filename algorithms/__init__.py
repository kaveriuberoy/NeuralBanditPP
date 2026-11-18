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


def build(name, n_actions, n_features, rng, **kwargs):
    return REGISTRY[name](n_actions, n_features, rng, **kwargs)
