"""
configs/improvement.py -- Every version of the new method, in one place.

Each entry is a name -> settings for algorithms/mc_dropout_bandit.py.
run_experiment.py looks names up here, so to try a new idea you add one
entry and run  python run_experiment.py --algos <name> ...

The main method and its ABLATIONS (each switches off or changes ONE thing,
so a difference in results can be credited to that one thing):

  MCDropoutTS          the proposed method: MC-dropout Thompson sampling,
                       dropout 0.5, no importance weight
  Abl-FixedGamma       same dropout network, but act greedily on the MEAN
                       prediction with the paper's fixed gamma = 0.005
                       -> is using the uncertainty what helps?
  Abl-WithIW           proposed method + the paper's 1/P importance weight
                       -> is removing the weight what helps?
  Abl-AdaptiveGamma    the original abstract's idea: e-greedy whose rate
                       gamma_t rises with MC-dropout uncertainty and with
                       "surprise" (a jump in prediction error)
  Abl-Dropout0.2       proposed method with a smaller dropout rate
                       -> how sensitive is it to p?
"""

MAIN = dict(hidden=50, lr=0.1, n_passes=10, gamma_min=0.005,
            mode="thompson", p_drop=0.5, importance_weight=False)

VARIANTS = {
    "MCDropoutTS":       dict(MAIN),
    "Abl-FixedGamma":    dict(MAIN, mode="adaptive_egreedy", k_sigma=0.0, k_surprise=0.0),
    "Abl-WithIW":        dict(MAIN, importance_weight=True),
    "Abl-AdaptiveGamma": dict(MAIN, mode="adaptive_egreedy", p_drop=0.2,
                              k_sigma=0.1, k_surprise=5.0, gamma_max=0.2),
    "Abl-Dropout0.2":    dict(MAIN, p_drop=0.2),
}
