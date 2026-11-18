"""
algorithms/random_policy.py -- Plays a uniformly random action every round.

It is the dotted "Random" line in the paper's Figure 1: the worst sensible
policy. Every method should be far below it; its accuracy is about 1/7 = 14%.
"""


class RandomPolicy:
    def __init__(self, n_actions, n_features, rng):
        self.K, self.rng = n_actions, rng

    def n_params(self):
        return 0

    def select(self, x_idx):
        return int(self.rng.integers(self.K))

    def update(self, x_idx, arm, reward):
        pass
