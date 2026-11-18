# NeuralBandit++ — reproducing and extending "A Neural Networks Committee for the Contextual Bandit Problem"

Allesiardo, Féraud & Bouneffouf (2014), arXiv:1409.8191.

This repository follows the course's suggested NeuralBandit++ layout. It has
two parts, kept in separate files:

- **the reproduction**: a plain-numpy reproduction of **NeuralBandit1, 2 and 3**
  and the paper's baselines (**Random, Banditron, LinUCB, CTS**), described
  in this README;
- **the improvement**: MC-dropout Thompson sampling, described in
  [IMPROVEMENT.md](IMPROVEMENT.md).

A shared evaluation suite measures every metric on the course's "what counts
as improvement" list.

```
NeuralBanditPP/
├── main.py                    the one script: run | cost | report
├── README.md                  the reproduction (this file)
├── IMPROVEMENT.md             the improvement
├── requirements.txt
│                              (R) = reproduction   (I) = improvement
├── algorithms/
│   ├── baselines.py           (R) Random, Banditron, LinUCB, CTS
│   ├── neural_bandit.py       (R) NeuralBandit1 / 2 / 3
│   └── mc_dropout_bandit.py   (I) MCDropoutTS + its ablations
├── models/
│   ├── mlp_bank.py            (R) the paper's networks (many MLPs at once)
│   └── mc_dropout_mlp.py      (I) networks with dropout -> uncertainty
├── exploration/
│   ├── paper.py               (R) e-greedy + EXP3
│   └── uncertainty.py         (I) uncertainty-driven exploration
├── nonstationary/
│   └── stream.py              the data stream, incl. class-rotation drift
├── data/
│   └── covertype.py           load + binarize Forest Cover Type (94 features)
├── evaluation/
│   ├── metrics.py             regret, reward, adaptation, statistics, cost
│   └── report.py              figures, PASS/FAIL checks, REPORT.md
├── llm/                       empty on purpose (see its README)
└── results/                   each folder: REPORT.md, cost.csv, figures/, raw/
    ├── reproduction/          (R) the paper-faithful reproduction
    ├── diagnostics/           (R) why NeuralBandit freezes (not the reproduction)
    └── improvement/           (I) MC dropout vs. the reproduction
```

Git keeps the reproduction frozen as the tag `reproduction-v1`. `git log`
shows the reproduction, the improvement and the later reorganisation of
files as separate commits.

---

## 1. Quick start

```bash
pip install -r requirements.txt

# Code check on fake data (about 2 minutes; numbers are meaningless)
python main.py run --synthetic --steps 50000 --runs 2 --out results/test
python main.py report --results results/test --prefix synthetic_ --target 0.2

# Real data: without --data, the dataset is downloaded straight from the UCI
# repository with ucimlrepo (fetch_ucirepo(id=31)) and cached in data/.
# --data path/to/covtype.data.gz uses a local copy instead.
# Paper protocol: the six methods of Figure 1, 2.5M rounds, gamma=0.005, gamma_model=0.1
python main.py run --runs 10 --out results/reproduction
python main.py run --runs 10 --out results/reproduction --nonstationary
python main.py cost --out results/reproduction
python main.py report --results results/reproduction
```

`python main.py run --help` lists every option. `--algos` takes method names,
or the shortcuts `PAPER` (Figure 1's six methods, the default) and
`IMPROVEMENT`.

**Runtime** (one 2.5M-round run on one core): Random and Banditron under 1 min,
LinUCB and CTS about 2 min, NB2 about 14 min, NB3 about 17 min. Runs are
spread over your CPU cores.

---

## 1b. What "faithful to the paper" means here

**Rule:** we only implement what the original paper specifies. Where the paper is
ambiguous, we use the authors' later material to decide. We never use that
material to override something the paper states.

| Setting | Paper says | Our implementation |
|---|---|---|
| Data | 94 binary variables (5 equal-frequency bins per continuous column), shuffled, played in a loop, random start per run | same |
| Rounds | Figure 1 x-axis ends at 2.5M | 2,500,000 |
| Exploration | γ = 0.005, γ_model = 0.1 | same |
| Models | hidden sizes 1, 5, 25, 50, 100 × λ = 0.01, 0.1, 1 | same 15 models |
| Network | one hidden layer, sigmoid, quadratic error, weights in ]−0.5, 0.5[, N = dim(X)·C + C connections | same, **no bias terms** |
| Update | eq. (1): λ·x·δ / P_t(k) | same, applied to the **played** action |
| Drift | classes rotate (1→2, …, 7→1) every 500,000 rounds | same |
| Regret | vs. an offline classifier with 93% accuracy | 0.93 − reward, summed |
| Runs | 10 | 3 (compute limit; use `--runs 10`) |
| Methods | Random, Banditron, LinUCB, CTS, NB2, NB3 | same |

**Ambiguities, and how we settled them.** The sources are the follow-up
paper (Féraud, Allesiardo et al., *Random Forest for the Contextual Bandit
Problem*, AISTATS 2016) and the first author's 2021 re-implementation
(github.com/TheAmazingElys/NeuralBandit, on PyPI as `neuralbandit`).

- **Which network does eq. (1) train?** The indicator is printed as 1[k̂ = k]
  (the best guess). But Theorem 1's proof averages over the *played* action
  with weights P_t(k), and the author's code trains the played action's
  network. So we train the played action, and treat 1[k̂ = k] as a typo.
- **Regret reference and binning.** The author's code uses 0.93 as "the
  optimal policy" and equal-frequency `qcut` with 5 bins, exactly as we do.

**Deliberately not adopted.** These come from the 2021 code but contradict or
go beyond the 2014 paper:

- no importance weight (the paper has 1/P_t(k)),
- γ = 0.05 (the paper has 0.005),
- SGD momentum 0.9 (the paper uses plain steps),
- bias terms (the paper's N formula has none).

**Diagnostics.** `results/diagnostics/` holds the earlier 1.5M-round
experiments: networks with biases, the importance-weight caps (5, 10, 50),
the eq. (1) "best guess" reading, and an alternative NeuralBandit3. They are
not part of the reproduction. They explain *why* the method as published
behaves the way it does (see section 5).

## 2. How we decide the paper is reproduced

The professor's answer: **compare cumulative regret as in Figure 1, and the
neural method has to do better than LinUCB.**

`evaluation/report.py` (part 2) turns that criterion, and every other
statement the paper makes about Figure 1, into a PASS/FAIL test. Results
appear at the bottom of `results/reproduction/REPORT.md`.

| ID | Claim from the paper (Section 5) |
|---|---|
| **S1** | **NeuralBandit2 has lower cumulative regret than LinUCB** (professor's criterion) |
| S2 | NeuralBandit2 has the lowest regret of all methods |
| S3 | Banditron has the highest regret |
| S4 | LinUCB and CTS perform alike |
| S5 | last-100k accuracy within 3 points of the paper (57 / 72 / 73 / 73 / 76 %) |
| S6 | final cumulative regret within 15% of the value read off Figure 1 (stationary) |
| N1 | after the first drift, Banditron beats LinUCB and CTS |
| N2 | NeuralBandit2 and 3 beat Banditron on non-stationary data |
| N3 | NeuralBandit3 is more robust to drift than NeuralBandit2 |
| N4 | final cumulative regret within 15% of Figure 1 (non-stationary) |

S2 and S3 rank only the methods plotted in Figure 1.

**Regret definition.** As in the paper, cumulative regret is the running sum of
(0.93 − reward). The 0.93 is the accuracy of an offline classifier fitted to the
whole dataset. The report also gives regret against a perfect oracle
(1 − reward), which is the textbook definition.

---

## 3. What counts as improvement — where each metric lives

| Course metric | How it is measured here | Where |
|---|---|---|
| Cumulative reward | total number of correct actions | `metrics.cumulative_reward` |
| Cumulative regret | running sum of (0.93 − reward), and of (1 − reward) | `metrics.cumulative_regret` |
| Instantaneous regret | regret per round, smoothed over 10,000 rounds (= 1 − moving accuracy) | `metrics.instantaneous_regret`, plot |
| Adaptation time after drift | rounds after a drift until moving accuracy is back to 95% of its pre-drift level | `metrics.adaptation_times`, drift-zoom plot |
| Sample efficiency | rounds until moving accuracy first reaches a target (default 65%) | `metrics.rounds_to_target` |
| Inference / training cost | µs per `select` (inference) and per `update` (training) | `metrics.measure` |
| Memory and latency | parameter count, model memory, peak allocation; p50/p95 latency per decision | `metrics.measure` |

All of these live in `evaluation/metrics.py`.

**Statistics.** Run *i* of every method starts at the same data row with the
same seed, so the runs are paired. `metrics.paired_test` compares two methods
run by run, which removes the luck of "which part of the data a run happened
to start in". The report shows each method's mean ± 95% confidence interval
and a paired t-test p-value against the baseline (`--baseline`, default
LinUCB). With few runs, treat p-values as rough guidance.

---

## 4. File-by-file explanation

### `data/covertype.py` — turning the spreadsheet into bandit contexts

Forest Cover Type has 581,012 rows, each a 30 m × 30 m patch of Colorado
forest. Each row has:

- 10 measurements (elevation, slope, distance to water, …),
- 4 yes/no wilderness-area columns,
- 40 yes/no soil-type columns,
- the tree species covering the patch (1–7).

Following the paper:

1. Each measurement is cut into 5 equal-sized groups (quintiles), and each
   group becomes a yes/no feature: 50 features. `rank(method="first")`
   breaks ties so the groups really are equal.
2. The 44 yes/no columns stay as they are. 50 + 44 = **94 features**.
3. Species 1–7 become actions 0–6. The rows are shuffled once.

Every row has exactly **12** features equal to 1, so we store just those 12
positions. Multiplying weights by a mostly-zero vector is the same as adding
up 12 rows, and it is much faster. The first load is cached as
`data/covtype_binary.npz`.

**Where the data comes from.** By default it is downloaded directly from the
UCI repository with `ucimlrepo` (`fetch_ucirepo(id=31)`). `--data` uses a
local copy instead: the UCI file `covtype.data.gz`, or any CSV of the same
table. Columns are matched by name (10 measurements, `Wilderness_Area1–4`,
`Soil_Type1–40`), so the order a source lists them in does not matter. The
experiments in `results/` used a CSV copy of the UCI table, checked against
UCI's published size and class counts (581,012 rows, identical per-class
totals). The UCI download produces the same 94-feature contexts.

The paper does **not** standardize the measurements (no `StandardScaler`): it
bins them. It also uses no train/test split, because a bandit learns online
from one stream. `make_synthetic()` makes fake data with the same
shape, for testing only.

### `nonstationary/stream.py` — the game

- At round t, the algorithm sees row `(start + t)`, wrapping around at the
  end ("played in loop"). Each run starts at a random row.
- The algorithm is told only **1 or 0 for the action it chose**, never
  which action was right. That limited feedback is what makes this a bandit
  problem rather than ordinary classification.
- **Drift** (`--nonstationary`): every 500,000 rounds the class meanings
  rotate (1→2, 2→3, …, 7→1), so everything learned becomes wrong at once.
  The code is `label = (label + t // 500000) % 7`.

### `exploration/paper.py` — the paper's exploration tools

**ε-greedy, for choosing an action.** `P(k) = (1 − γ)·1[k = best] + γ/K`:
usually play the best-looking action, and play a random one with small
probability γ (0.005 in the paper). `egreedy_prob` returns P(k), which is
needed for the importance weight. This fixed γ is the limitation the
improvement targets: it never changes, however confident or confused the
model is.

**EXP3, for choosing which network to trust.** Network settings (hidden size,
learning step) normally get chosen on held-out data, but an online learner
has none. The paper's answer is to train 15 models at once and let a second
bandit, EXP3, learn which to trust:

- Each model has a trust weight. A model is picked in proportion to trust,
  plus a little uniform randomness (γ_model = 0.1), as in eq. 2.
- When the picked model earns a reward, its trust goes up. The boost is
  divided by the chance it was picked, so surprising successes count more
  (eq. 3).
- Trust is stored as a logarithm to avoid overflow after millions of rounds.

### `models/mlp_bank.py` — the neural networks

- One network per action: 94 inputs → C hidden sigmoid units → 1 sigmoid
  output, read as "chance this action is right". There are no bias terms,
  because the paper counts N = dim(X)·C + C connections. `--use_bias` adds
  them for experiments. The training step is one
  back-propagation step on ½(output − reward)², with weights initialised in
  (−0.5, 0.5), as in the paper.
- **Back-propagation in three lines.** `d_out` is the output error times the
  sigmoid slope. `d_hid` is that error sent back to each hidden unit. Each
  weight then moves by −(learning step) × (importance weight) × (input) ×
  (error).
- **Bank.** All 15 models × 7 actions = 105 networks are stored in stacked
  arrays and updated with one numpy call. Smaller networks are padded to
  100 hidden units with "dead" units that are masked out, so they still
  behave exactly like small networks.
- **`clip_iw`** is an optional cap on the importance weight (section 5).

### `algorithms/neural_bandit.py` — the paper's method

- **NeuralBandit1:** one model. It plays the highest output (with γ
  exploration) and trains the played action's network with the gradient
  divided by P(action) (eq. 1). On average this equals training with full
  information (Theorem 1).
- **NeuralBandit2:** 15 models and one EXP3. EXP3 picks the model that
  chooses the action, and every model trains on every reward. *Our
  choice:* the importance weight uses the true probability the action was
  played, Σ_m P(m)·P_m(k), which keeps Theorem 1 valid.
- **NeuralBandit3:** one EXP3 per action, so each action can be scored by a
  different model. *Our choice:* only the played action's EXP3 is updated,
  since only it observed a result. The paper is ambiguous on this.

### `algorithms/baselines.py` — the comparison methods

**Random** plays a uniformly random action every round, so its accuracy is
about 1/7 (14%). It is the dotted line in Figure 1, and every method should
end up far below it.

The other three are linear: a weighted sum of features, so they cannot model
interactions between features.

- **Banditron:** a perceptron with γ exploration and importance-weighted
  updates.
- **LinUCB:** a ridge regression per action. Score = estimate + α ×
  uncertainty, so uncertain actions get a bonus. It uses the
  Sherman–Morrison update instead of inverting a matrix every round.
- **CTS:** the same regression, but it randomly samples a plausible score
  from its uncertainty and plays the best sample.

The paper does not give α (LinUCB), v (CTS) or Banditron's γ. We use 0.2,
0.1 and 0.005; say so in your report.

### `evaluation/metrics.py` — every number (sections 2–3)

The file has three parts:

1. **Performance:** regret, reward, accuracy, adaptation time and sample
   efficiency, all computed from the saved rewards.
2. **Statistics:** 95% confidence intervals and paired t-tests.
3. **Cost:** timing with `perf_counter_ns` around every `select` and
   `update`, plus memory from the model's arrays and Python's `tracemalloc`.

### `evaluation/report.py` — figures, checks, report

The file has three parts:

1. **Figures:** Figure 1 (cumulative regret), instantaneous regret, and a
   zoom on each drift. Every method keeps the same colour in every figure.
2. **Reproduction check:** the PASS/FAIL table, including the values read
   off Figure 1.
3. **`build_report()`:** writes `REPORT.md` and `figures/` into a results
   folder. It can merge several folders, so the improvement is compared
   against the reproduction's own runs without copying them.

### `main.py` — the one script

- **`python main.py run`** plays every (method, run) pair in parallel and
  saves a `runs × rounds` array of 0/1 rewards to
  `<out>/raw/<setting>__<method>.npz`. Saving raw rewards means any metric
  can be computed later without re-running. `--tag` labels variants, e.g.
  `NeuralBandit2+clip10`.
- **`python main.py cost`** times each method alone on a short run and
  writes `<out>/cost.csv`.
- **`python main.py report`** writes `REPORT.md` and `figures/` for a
  results folder.
- **`REGISTRY`**, near the top, maps names to classes. **To add a method:**
  give it `select(x_idx)` and `update(x_idx, arm, reward)` (and optionally
  `n_params()`), then add one line there.

---

## 5. Reproduction results

### 5a. Paper-faithful reproduction (3 runs × 2.5M rounds, protocol in section 1b)

Full tables are in `results/reproduction/REPORT.md`, with figures in
`results/reproduction/figures/`.

| Method | Accuracy, last 100k (paper) | Stationary regret (Fig. 1) | Non-stationary regret (Fig. 1) |
|---|---|---|---|
| Random | 14.4% | 1,968k (~2,000k) ✓ | 1,968k (~1,970k) ✓ |
| Banditron | 58.7% (57%) | 897k (~945k) ✓ | 1,007k (~1,070k) ✓ |
| LinUCB | 72.0% (72%) | 526k (~545k) ✓ | 1,258k (~1,490k) ✗ lower |
| CTS | 71.9% (73%) | 527k (~545k) ✓ | 1,282k (~1,570k) ✗ lower |
| NeuralBandit2 | 70.5% (76%) | 607k (~460k) ✗ higher | **780k (~765k) ✓** |
| NeuralBandit3 | 29.4% (73%) | 1,596k (~545k) ✗ | 1,943k (~665k) ✗ |

(✓ = within 15% of the value read off Figure 1.)

**What reproduces**

- All four baselines on stationary data, to within a few percent of Figure 1.
- Random and Banditron on non-stationary data.
- NeuralBandit2 on **non-stationary** data. It has the lowest regret of all
  methods (780k vs LinUCB 1,258k, p = 0.006), matching Figure 1's value.
- Banditron adapting faster than LinUCB and CTS after the first drift.

**What does not reproduce**

- **The professor's criterion on stationary data (S1).** As published,
  NeuralBandit2 ends with *more* regret than LinUCB: 607k vs 526k, p = 0.014.
  Its accuracy, 70.5%, falls short of the paper's 76%.
- **NeuralBandit3.** It is near-random on both streams: 29% stationary,
  with runs ranging from 5% to 49%, and 4% non-stationary.
- **LinUCB and CTS on non-stationary data** come out *better* than in the
  paper (16–18% less regret). The paper gives neither α nor v, so their drift
  behaviour depends on our choice of these settings.

**Why the neural methods fall short.** The diagnostics show why. With γ =
0.005, an explored action's update is multiplied by 1/P ≈ 1,400. That drives
its sigmoid output to exactly 0 or 1, where the squared-error gradient
vanishes, so the network stops learning. NeuralBandit3 suffers most because
it lets a separate EXP3 per action pick a model, so a single frozen network
that always outputs 1 can capture an action. This is the opposite of the
paper's argument that NeuralBandit3 is more robust to "bad local minima".

### 5b. Diagnostics (not part of the reproduction; `results/diagnostics/`)

These were run before the faithful protocol was fixed: 1.5M rounds, networks
with biases.

| Change (NOT in the paper) | NeuralBandit2 acc. | Effect |
|---|---|---|
| none (as published, with biases) | 67.1% | networks freeze |
| cap 1/P at 5 | 78.3% | beats LinUCB |
| cap 1/P at 10 | 76.7% | beats LinUCB (regret 286k vs 316k, p = 0.005) |
| cap 1/P at 50 | 73.8% | accuracy beats LinUCB, regret does not |
| eq. (1) "best guess" reading | 73.7% | — |

With a cap of 10, NeuralBandit3 reaches 73.9%, which is the paper's number.
This means the paper's stationary results are recovered once the importance
weights are kept small. The paper does not describe doing that. The first
author's 2021 code drops the weights altogether.

### 5c. Cost (`results/reproduction/cost.csv`)

NeuralBandit2 has a median decision latency of about 0.5 ms, roughly 7× that
of LinUCB. It also has about 6× as many learned weights (no-bias count),
because the committee trains 15 models × 7 networks.

### 5d. Implications for the project

The gap (step 4 of the workflow) is well supported. A fixed γ combined with
1/P weighting makes the published method unstable. It loses to LinUCB on
stationary data and only wins under drift. An exploration rate driven by
uncertainty (MC dropout) keeps P(k) from becoming tiny, which addresses
exactly this. Compare your method against the faithful NeuralBandit2, and
against the capped diagnostic version, so any gain is credited to the
uncertainty mechanism rather than to smaller weights alone.

## 6. Reproduction variants (command-line switches)

| Switch | What it tests |
|---|---|
| `--clip_iw 5 / 10 / 50` | *(diagnostic, not in the paper)* cap on the importance weight 1/P |
| `--update_rule greedy_only` | *(diagnostic)* eq. (1)'s printed indicator 1[k̂ = k] taken literally. Theorem 1 rules this reading out |
| `--use_bias` | *(diagnostic)* add bias terms (the paper has none) |
| `--nb3_exp3_reward accuracy` | *(diagnostic)* NeuralBandit3's per-action EXP3 trusts a model for how well it *predicted* the outcome, 1 − (prediction − reward)², instead of the raw 0/1 reward |
| `--tag NAME` | labels the variant in results, e.g. `NeuralBandit2+eq1` |

These are options of `python main.py run` and `python main.py cost`.
`python main.py report` runs the PASS/FAIL checks once per NeuralBandit2
variant it finds. For example, the diagnostics were run with:

```bash
python main.py run --data covtype.data.gz --runs 3 --steps 1500000 --use_bias \
       --algos NeuralBandit2 --clip_iw 10 --tag clip10 --out results/diagnostics
```

## 7. The improvement

The MC-dropout improvement, its ablations and results are described in
[IMPROVEMENT.md](IMPROVEMENT.md). Its code lives in the files marked (I) in
the tree at the top, and its results in `results/improvement/`.
