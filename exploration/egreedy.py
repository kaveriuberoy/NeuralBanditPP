"""
exploration/egreedy.py -- The paper's exploration rule, in one place.

    P(k) = (1 - gamma) * 1[k = greedy]  +  gamma / K

"Usually play the action you think is best; with a small probability gamma,
play a uniformly random action instead."  Every algorithm that explores this
way (NeuralBandit1/2/3, Banditron) imports these two helpers, so if you invent
a better exploration rule you only need to write two similar functions.
"""


def egreedy_draw(greedy, K, gamma, rng):
    """Sample an action from P(k). Uses one random number, not rng.choice (faster)."""
    if rng.random() < gamma:
        return int(rng.integers(K))
    return int(greedy)


def egreedy_prob(action, greedy, K, gamma):
    """P(action) under the rule above -- needed for the importance weight 1/P."""
    return (1 - gamma) * (action == greedy) + gamma / K
