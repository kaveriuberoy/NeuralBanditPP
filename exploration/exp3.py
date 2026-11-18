"""
exploration/exp3.py -- The EXP3 adversarial bandit (Auer et al. 2002), paper eqs. (2)-(3).

NeuralBandit2 and NeuralBandit3 use EXP3 to choose *which neural-network model*
(which hidden size / learning rate) to trust.  Each model is an "arm" of EXP3.

    P(m) = (1 - g) * w_m / sum_i w_i  +  g / M                         (2)
    w_m <- w_m * exp( g * reward / (P(m) * M) )   for the chosen m only  (3)

Over 1.5 million rounds the weights w_m can grow to numbers far too big for
a computer (exp(10,000) = overflow).  So we store log(w_m) instead and
subtract the largest one before exponentiating.  This changes nothing
mathematically, because P(m) only depends on the RATIOS of the weights.
"""

import numpy as np


class EXP3:
    def __init__(self, n_arms, gamma, rng):
        self.M = n_arms
        self.gamma = gamma
        self.logw = np.zeros(n_arms)        # all weights start at 1 (log 1 = 0)
        self.rng = rng
        self._p = None

    def probs(self):
        w = np.exp(self.logw - self.logw.max())
        self._p = (1 - self.gamma) * w / w.sum() + self.gamma / self.M
        return self._p

    def draw(self):
        p = self.probs()
        # inverse-CDF sampling: faster than rng.choice inside a tight loop
        m = int(np.searchsorted(np.cumsum(p), self.rng.random() * p.sum()))
        return min(m, self.M - 1)

    def update(self, m, reward):
        """Importance-weighted update of the arm that was actually used."""
        if reward:
            self.logw[m] += self.gamma * reward / (self._p[m] * self.M)
