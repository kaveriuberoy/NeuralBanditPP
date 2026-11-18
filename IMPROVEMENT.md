# Improvement: MC-dropout Thompson sampling (MCDropoutTS)

This is step 5 of the project workflow. The reproduction is frozen as the git
tag `reproduction-v1`. Nothing it uses was changed; see section 5 for the only
edits to existing files.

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

Run everything with:

```bash
bash run_improvement.sh path/to/covtype.data.gz      # 3 runs, all cores
bash run_improvement.sh path/to/covtype.data.gz 10   # 10 runs, as in the paper
```

The report is written to `results/improvement/REPORT.md`, with figures in
`figures/improvement/`. It compares every method against **NeuralBandit2 as
reproduced**, using paired t-tests by run seed. It also includes LinUCB, the
professor's bar.

## 5. File-by-file explanation of what was added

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

### `configs/improvement.py` — every version in one place

`MAIN` holds the proposed settings. `VARIANTS` maps each name in the table
above to its settings. To try a new idea, add one entry here.

### `run_improvement.sh` — one command for all experiments

It runs all five versions on both data streams, benchmarks their cost, and
builds the comparison report. It only *reads* the reproduction's results.

### Changes to existing files (all additive)

- `algorithms/__init__.py`: `build()` also looks names up in
  `configs/improvement.py`.
- `make_report.py`: `--results` accepts several folders, plus `--plot`,
  `--no_checks` and `--title`. Its default behaviour is unchanged, and the
  reproduction's report regenerates identically.
- `evaluation/plots.py`: fixed colours for the new methods.

Use `git diff reproduction-v1` to see every change since the reproduction.

## 6. Results

*Filled in after the full experiments: see `results/improvement/REPORT.md`.*
