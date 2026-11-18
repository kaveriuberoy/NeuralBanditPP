# Improvement: MC-dropout Thompson sampling (MCDropoutTS)

This is step 5 of the project workflow. The improvement's code lives in its own
files, marked (I) in the README's file tree. The reproduction's files were not
changed to add it, and the reproduction is frozen as the git tag
`reproduction-v1`.

## 1. The gap this addresses

From the reproduction (README, section 5):

- NeuralBandit explores with a **fixed** rate γ = 0.005, whether the model is
  untrained, well trained, or has just been made wrong by a drift.
- Its updates are multiplied by 1/P(action). For an explored action that is
  about **1,400**. One such step pushes a sigmoid output to exactly 0 or 1,
  where the squared-error gradient is zero, so the network **freezes**.
- As a result, the published NeuralBandit2 loses to LinUCB on stationary data
  (607k vs 526k regret), and NeuralBandit3 collapses to near-random.

## 2. The method in plain terms

1. **One small network per action**, the same shape as the paper's (94 → 50
   hidden sigmoid units → 1 output, no biases), but trained **with dropout**.
   Dropout randomly switches off half of the hidden units at each step.
2. **Monte Carlo dropout.** To decide, the network is run **10 times** with
   different random units switched off. Each of the 10 runs is a *plausible
   version* of the network.
3. **Thompson sampling.** Each action is played with probability equal to the
   share of those 10 versions that rank it best. A 0.5% floor of uniformly
   random play (the paper's γ) is added.
   - When the model is confident, all 10 versions agree, so it exploits.
   - When it is unsure, typically after a drift, the versions disagree, so it
     **tries the actions it is unsure about**, not random ones.
4. **No importance weight.** Each update is a plain gradient step, which
   removes the freezing. The first author's own 2021 code does the same.

## 3. How the design was chosen (calibration probes)

Before the full experiments, short probes were run on the real data: 450k
rounds, drifts every 150k, one seed. These are *design* evidence; the full
experiments in section 6 are the *results*. Accuracy is per 30k-round block.

| Design | Calm-period acc. | First 30k after a drift | Next 30k | Verdict |
|---|---|---|---|---|
| Adaptive γ_t from uncertainty, **with** 1/P weight | 36–38% | 7–10% | — | freezes, as in the paper |
| Adaptive γ_t (abstract's original idea), no 1/P | 68% | 38% | 45% | no better than fixed γ |
| Adaptive γ_t + "surprise" signal, no 1/P | 68% | 36–38% | 45% | surprise keeps γ high, no faster recovery |
| Fixed γ = 0.005, dropout net, no 1/P | 69–70% | 39% | 42% | strong simple baseline |
| **Thompson, dropout 0.5, no 1/P** | 67% | **52–53%** | **63–64%** | **much faster recovery** |
| Thompson, dropout 0.2, no 1/P | 69% | 38–42% | 52% | in between |

**Findings that shaped the design**

1. Removing 1/P is what stops the freezing. It also makes a plain fixed-γ
   network competitive.
2. Using the uncertainty to set **how much** to explore (adaptive γ_t) did not
   help. The dropout spread barely changes over training (median ≈ 0.065),
   and in this dataset's drift the contexts do not change, only the correct
   answer, so input-based uncertainty does not jump at a drift.
3. Using the uncertainty to decide **which action** to explore (Thompson) did
   help, clearly so after drifts, at a cost of about 2 points in calm periods.

So the proposal shifts from the abstract's "adaptive exploration rate" to
"uncertainty-*directed* exploration". The original idea stays in as an ablation
(`Abl-AdaptiveGamma`), so its result can be reported honestly.

## 4. Experiments

The protocol is identical to the reproduction:

- 2.5M rounds;
- stationary and non-stationary data (classes rotate every 500k);
- the same run seeds, so every run pairs with the reproduction's run of the
  same number.

| Name | What changes vs. MCDropoutTS | Question it answers |
|---|---|---|
| **MCDropoutTS** | — (proposed method) | Does it beat NeuralBandit2 and LinUCB? |
| Abl-FixedGamma | act greedily on the mean, fixed γ = 0.005 | Does using the uncertainty matter? |
| Abl-WithIW | put the paper's 1/P weight back | Does removing the weight matter? |
| Abl-AdaptiveGamma | e-greedy with uncertainty- and surprise-driven γ_t | Did the abstract's original idea work? |
| Abl-Dropout0.2 | dropout 0.2 instead of 0.5 | How sensitive is it to the dropout rate? |

Run everything with the following commands (`--runs 10` matches the paper;
we used 3):

```bash
python main.py run  --data covtype.data.gz --runs 3 --out results/improvement --algos IMPROVEMENT
python main.py run  --data covtype.data.gz --runs 3 --out results/improvement --algos IMPROVEMENT --nonstationary
python main.py cost --data covtype.data.gz --out results/improvement --algos IMPROVEMENT
python main.py report --results results/improvement results/reproduction --improvement
```

`IMPROVEMENT` is shorthand for all five versions. The report is written to
`results/improvement/REPORT.md`, with figures in `results/improvement/figures/`.
It reads the reproduction's runs from `results/reproduction/` without copying
or changing them. It compares every method against **NeuralBandit2 as
reproduced**, using paired t-tests by run seed. It also includes LinUCB, the
professor's bar.

## 5. File-by-file explanation of the improvement's files

### `models/mc_dropout_mlp.py` — the network that knows when it is unsure

- **Weights.** `W1` (actions × 94 × hidden) and `W2` (actions × hidden), drawn
  uniformly from (−0.5, 0.5) as in the paper, with no biases.
- **`predict(x_idx)`.** It computes each hidden layer once. Then it makes 10
  random dropout masks (each unit kept with probability 1 − p and scaled by
  1/(1 − p)), and produces 10 outputs per action. It returns their **mean**
  (the prediction), their **standard deviation** (uncertainty) and all 10
  passes (for Thompson sampling). All 10 passes × 7 actions are one numpy
  operation.
- **`update(...)`.** One back-propagation step on the played action's
  network, through the dropout mask of the first pass. That is ordinary
  dropout training: switched-off units do not learn this step.
- **`loss`.** `"mse"` is the paper's squared error. `"bce"` is cross-entropy,
  whose gradient never vanishes. It is kept as an option; in the probes it was
  worse with 1/P weights, so it is not used.

### `exploration/uncertainty.py` — turning uncertainty into action probabilities

- **`probabilities(mean, std, passes)`** returns P(k) for every action, the
  *exact* probability with which it will be played.
  - **`mode="thompson"`:** P(k) = (1 − γ) × (share of passes where k is
    best) + γ/7.
  - **`mode="adaptive_egreedy"`:** P(best) gets 1 − γ_t, and every action
    gets γ_t/7.
- **γ_t** = γ_min + k_σ × (uncertainty of the best action) + k_surprise ×
  (surprise), clipped to [γ_min, γ_max]. With both k's at 0 it is the fixed
  γ_min. The main method uses that, with Thompson providing the
  uncertainty-driven part.
- **Surprise.** Two running averages of the squared prediction error are
  kept: a fast one (~100 rounds) and a slow one (~2,000 rounds). Surprise is
  how far the fast one has risen above the slow one, meaning "errors just
  jumped". `observe(...)` feeds them after every round.

### `algorithms/mc_dropout_bandit.py` — the new bandit

It has the same `select` / `update` interface as every other method.

- **`select`:** predict, get P from the exploration module, then draw an
  action from P with one random number.
- **`update`:** tell the exploration module the prediction error, then take
  one gradient step. It is multiplied by 1/P only if `importance_weight=True`
  (the ablation).
- **`gamma_log`** records γ_t every 1,000 rounds, for plotting how
  exploration changes over time.
- **`VARIANTS`**, at the bottom of the file, holds every version by name.
  `MAIN` is the proposed settings, and each ablation changes one thing.
  To try a new idea, add one entry there and run
  `python main.py run --algos <name>`.

### Shared files the improvement uses

- **`main.py`** looks the five names up in `VARIANTS`, and its `--algos
  IMPROVEMENT` shortcut and `report --improvement` preset run and report
  them.
- **`evaluation/`** measures and reports them exactly as it does the
  reproduction's methods: same metrics, same statistics, same figures.

## 6. Results (3 runs × 2.5M rounds, same seeds as the reproduction)

Full tables are in `results/improvement/REPORT.md`, with figures in
`results/improvement/figures/`. Regret is cumulative (0.93 − reward), so lower is
better. p-values come from paired t-tests by run seed.

| Method | Stationary regret | vs LinUCB | Drifting regret | vs NeuralBandit2 |
|---|---|---|---|---|
| LinUCB (reproduced) | 526k | — | 1,258k | worse |
| NeuralBandit2 (reproduced, as published) | 607k | worse (p = 0.014) | 780k | — |
| **MCDropoutTS** (proposed) | 543k | worse (p = 0.003) | **696k** | **better (p = 0.005)** |
| Abl-FixedGamma | 518k | tie (p = 0.38) | **663k** | better (p = 0.006) |
| Abl-WithIW | 1,317k | freezes | 1,580k | freezes |
| Abl-AdaptiveGamma (abstract's idea) | **514k** | **better (p = 0.026)** | 682k | better (p = 0.059) |
| Abl-Dropout0.2 | **488k** | **better (p < 0.001)** | 902k | not significant |

Last-100k accuracy, stationary: MCDropoutTS 73.5%, AdaptiveGamma 75.2%,
Dropout0.2 75.9%, NeuralBandit2 70.5%, LinUCB 72.0%.

Mean recovery time after a drift: MCDropoutTS 130k rounds (fastest of the
neural methods), AdaptiveGamma 138k, NeuralBandit2 158k, FixedGamma 178k,
LinUCB 280k.

Cost: MCDropoutTS has a median decision latency of about 0.3 ms with 33k
weights. NeuralBandit2 needs about 0.5 ms and 361k weights, and LinUCB
about 0.07 ms and 63k numbers.

### What the ablations say

1. **The proposed method improves on the published one.** It has 11% less
   regret on drifting data (696k vs 780k, p = 0.005) and 11% less on
   stationary data (543k vs 607k). It also needs about 11× fewer weights
   and runs faster.
2. **Most of that gain comes from removing the 1/P weight**, not from the
   uncertainty. Putting the weight back (Abl-WithIW) freezes the networks in
   both settings. Removing it with no uncertainty at all (Abl-FixedGamma)
   performs as well as or better than the proposed method.
3. **MC-dropout Thompson sampling did not pay off at the paper's drift
   spacing.** The short probes (drifts every 150k) showed much faster
   recovery. With drifts every 500k, its faster recovery (130k vs 178k
   rounds) is outweighed by the extra exploration it does during the long
   calm periods.
4. **The abstract's original idea, adaptive γ, is the most consistent.** It
   is the only version that beats LinUCB on stationary data (514k vs 526k,
   p = 0.026) while also beating NeuralBandit2 under drift (682k vs 780k;
   p = 0.059, so not quite significant with 3 runs).
5. **The dropout rate is a trade-off.** Dropout 0.2 is best on stationary
   data (488k) but worst of the no-weight versions under drift (902k).

### Honest summary for the write-up

Against the published method, the improvement works: it is better in both
settings, smaller and faster. Against the professor's bar, beating LinUCB, it
works under drift (by a wide margin), but on stationary data only the
adaptive-γ and dropout-0.2 versions clear it. The ablations attribute most
of the gain to stable training (no importance weight). Uncertainty-directed
exploration contributes faster drift recovery, but not lower overall regret
at this drift frequency. The proposed main method was chosen before these
runs, on short probes. Report it as the main method, and present the
adaptive-γ result as a finding of the ablation study rather than switching
the main method after seeing the results.
