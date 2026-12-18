"""
algorithms/regularized_bandit.py - A point of comparison for the improvement:
the plain network regularised with L1 or L2 weight penalties instead of
dropout.

My previous ablations show that dropout does not help:
the plain network (Abl-BCE-NoDropout) beats MCDropoutTS-Tuned-BCE in both
settings.  But dropout is two things at once: a source of uncertainty for
Thompson sampling + a regulariser.  This file asks whether the classic
regularisers do any better than dropout: if L1 or L2 also fail to beat
the plain network, then on this benchmark the network simply does not
need regularising (it sees millions of rounds, with 94 binary inputs, 4.7k weights per action), 
and dropout's cost is the cost of regularising at all, not something specific to dropout.

This is not a new method; it is a comparison.  It reuses the
improvement's network and bandit unchanged and only adds a penalty to
the training step.

THE PENALTIES
    Every update trains one network: that of the played action k.  After its
    usual gradient step (models/mc_dropout_mlp.py), all of that network's
    weights (W1[k], 94 x C, and W2[k], C) are regularised:

    l2 > 0   weight decay, the gradient of  (l2/2) * ||w||^2:
                 w <- (1 - lr * l2) * w
             shrinks every weight by the same fraction, so large weights
             shrink most; nothing becomes exactly 0.
    l1 > 0   the penalty  l1 * |w|, applied as a proximal step
             (soft-thresholding):
                 w <- sign(w) * max(|w| - lr * l1, 0)
             shrinks every weight by the same amount, and weights smaller
             than lr*l1 are set to exactly 0, which leads to a sparse network.

    Both can be set at once (elastic net).  Biases do not exist here (the
    paper's networks have none), so every weight is penalised.

Same interface as every other method:
    arm = algo.select(x_idx)
    algo.update(x_idx, arm, reward)
"""

import numpy as np

from models.mc_dropout_mlp import MCDropoutMLP
from algorithms.mc_dropout_bandit import MCDropoutBandit, VARIANTS


class RegularizedMLP(MCDropoutMLP):
    """MCDropoutMLP + an L1 and/or L2 penalty on the updated network."""

    def __init__(self, *args, l1=0.0, l2=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.l1, self.l2 = l1, l2

    def update(self, x_idx, k, y, iw=1.0):
        super().update(x_idx, k, y, iw) # the usual gradient step
        if self.l2 > 0: # weight decay
            shrink = 1.0 - self.lr * self.l2
            self.W1[k] *= shrink
            self.W2[k] *= shrink
        if self.l1 > 0: # soft-thresholding
            t = self.lr * self.l1
            for W in (self.W1[k], self.W2[k]): # views: edited in place
                np.copyto(W, np.sign(W) * np.maximum(np.abs(W) - t, 0.0))

    @classmethod
    def wrap(cls, net, l1=0.0, l2=0.0):
        """Turn an existing MCDropoutMLP into a RegularizedMLP with the same
        weights and the same random generator (no new random draws)."""
        reg = cls.__new__(cls)
        reg.__dict__.update(net.__dict__)
        reg.l1, reg.l2 = l1, l2
        return reg

    def sparsity(self):
        """Share of weights that are exactly 0 (only L1 produces these)."""
        return float(((self.W1 == 0).sum() + (self.W2 == 0).sum()) / self.n_params())


class RegularizedBandit(MCDropoutBandit):
    """MCDropoutBandit whose network is a RegularizedMLP.  Selection,
    exploration and the update are unchanged; only the training step differs."""

    def __init__(self, n_actions, n_features, rng, l1=0.0, l2=0.0, **kwargs):
        super().__init__(n_actions, n_features, rng, **kwargs)
        # Wrap the network the parent built rather than building a new one:
        # same initial weights and same random stream as Abl-BCE-NoDropout
        # with the same seed, so the runs stay paired, and l1 = l2 = 0
        # reproduces Abl-BCE-NoDropout exactly.
        self.net = RegularizedMLP.wrap(self.net, l1=l1, l2=l2)


# REG_VARIANTS - by name, like VARIANTS in algorithms/mc_dropout_bandit.py.
# main.py looks names up here too:  python main.py run --algos Reg-BCE-L2
#
# Each starts from the plain network (Abl-BCE-NoDropout: no dropout, learning
# step 1, cross-entropy, fixed gamma = 0.005) and adds one penalty, so any
# difference from Abl-BCE-NoDropout is due to the penalty alone.
#   Reg-BCE-L2   weight decay instead of dropout
#   Reg-BCE-L1   L1 (sparse weights) instead of dropout
#
# The strengths were chosen on the tuning seeds (10-13) with
# probes/run_probe.py --method reg (commands in probes/README.md), never on
# the reported seeds 0-9.  If the sweep picks other values, change them here.

PLAIN = VARIANTS["Abl-BCE-NoDropout"]

REG_VARIANTS = {
    "Reg-BCE-L2": dict(PLAIN, l2=1e-6),
    "Reg-BCE-L1": dict(PLAIN, l1=1e-5),
}
