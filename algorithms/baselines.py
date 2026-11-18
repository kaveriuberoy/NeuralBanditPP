"""
algorithms/baselines.py -- The four comparison methods of the paper's Figure 1.

Random
    Plays a uniformly random action every round: the dotted line in Figure 1,
    the worst sensible policy (accuracy about 1/7 = 14%).

The three LINEAR baselines below all score an action as a weighted SUM of the 94 binary features, so
they cannot represent interactions such as "high elevation AND soil type 29"
-- the limitation NeuralBandit removes.  The paper does not report their
hyper-parameters; the defaults here are our choices (state them in a report).

Banditron (Kakade et al. 2008)
    Perceptron + epsilon-greedy. Guess = highest score. After playing `a`:
        W[a]     += x / P(a)   if rewarded
        W[guess] -= x          always
    which on average equals the full-information perceptron update.

LinUCB, disjoint (Li et al. 2010)
    Per action, ridge regression A_k = I + sum x x^T,  b_k = sum r x.
    Score = theta_k.x + alpha * sqrt(x^T A_k^-1 x)   (estimate + uncertainty bonus).
    A_k^-1 is updated with Sherman-Morrison (no 94x94 inversion per round).

CTS -- Contextual Thompson Sampling (Agrawal & Goyal 2013)
    Same statistics as LinUCB; instead of a bonus, sample a plausible score
    x.mu ~ Normal(x.theta_k, v^2 x^T A_k^-1 x) and play the best sample.
    Sampling the scalar score directly is exact and avoids a Cholesky
    factorisation of a 94x94 matrix each round.
"""

import numpy as np

from exploration.paper import egreedy_prob


class RandomPolicy:
    def __init__(self, n_actions, n_features, rng):
        self.K, self.rng = n_actions, rng

    def n_params(self):
        return 0

    def select(self, x_idx):
        return int(self.rng.integers(self.K))

    def update(self, x_idx, arm, reward):
        pass


class Banditron:
    def __init__(self, n_actions, n_features, rng, gamma=0.005):
        self.K, self.gamma, self.rng = n_actions, gamma, rng
        self.W = np.zeros((n_actions, n_features))

    def n_params(self):
        return self.W.size

    def select(self, x_idx):
        s = self.W[:, x_idx].sum(axis=1)
        self.greedy = int(self.rng.choice(np.flatnonzero(s == s.max())))   # random tie-break
        if self.rng.random() < self.gamma:
            return int(self.rng.integers(self.K))
        return self.greedy

    def update(self, x_idx, arm, reward):
        if reward:
            self.W[arm, x_idx] += 1.0 / egreedy_prob(arm, self.greedy, self.K, self.gamma)
        self.W[self.greedy, x_idx] -= 1.0


class _RidgeStats:
    def __init__(self, n_actions, n_features, rng):
        self.K, self.D, self.rng = n_actions, n_features, rng
        self.Ainv = np.tile(np.eye(n_features), (n_actions, 1, 1))
        self.b = np.zeros((n_actions, n_features))
        self.theta = np.zeros((n_actions, n_features))

    def n_params(self):
        return self.Ainv.size + self.b.size + self.theta.size

    def _mean_var(self, x_idx):
        mean = self.theta[:, x_idx].sum(axis=1)
        var = self.Ainv[:, x_idx][:, :, x_idx].sum(axis=(1, 2))
        return mean, var

    def update(self, x_idx, arm, reward):
        Ai = self.Ainv[arm]
        u = Ai[:, x_idx].sum(axis=1)
        q = u[x_idx].sum()
        Ai -= np.outer(u, u) / (1.0 + q)
        self.b[arm, x_idx] += reward
        self.theta[arm] = Ai @ self.b[arm]


class LinUCB(_RidgeStats):
    def __init__(self, n_actions, n_features, rng, alpha=0.2):
        super().__init__(n_actions, n_features, rng)
        self.alpha = alpha

    def select(self, x_idx):
        mean, var = self._mean_var(x_idx)
        return int((mean + self.alpha * np.sqrt(var)).argmax())


class CTS(_RidgeStats):
    def __init__(self, n_actions, n_features, rng, v=0.1):
        super().__init__(n_actions, n_features, rng)
        self.v = v

    def select(self, x_idx):
        mean, var = self._mean_var(x_idx)
        return int((mean + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)).argmax())
