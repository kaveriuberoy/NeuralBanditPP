#!/usr/bin/env bash
# run_improvement.sh -- Runs the proposed method (MCDropoutTS) and its four
# ablations with EXACTLY the protocol and seeds of the reproduction
# (2.5M rounds, stationary + non-stationary, same run seeds), then builds a
# report that compares them against the reproduction's results.
#
# Usage:   bash run_improvement.sh path/to/covtype.data.gz [runs] [workers]
# Default: 3 runs (as the reproduction), all CPU cores.
#
# New results go to results/improvement/ and figures/improvement/;
# the reproduction's results/ folder is only READ, never changed.
set -euo pipefail

DATA=${1:?"give the path to covtype.data.gz (or a CSV copy)"}
RUNS=${2:-3}
WORKERS=${3:-$(python -c "import os; print(os.cpu_count())")}
OUT=results/improvement
METHODS="MCDropoutTS Abl-FixedGamma Abl-WithIW Abl-AdaptiveGamma Abl-Dropout0.2"

for SETTING in "" "--nonstationary"; do
  python run_experiment.py --data "$DATA" --runs "$RUNS" --workers "$WORKERS" \
         --out "$OUT" --algos $METHODS $SETTING
done

python benchmark_cost.py --data "$DATA" --algos $METHODS --out "$OUT/cost.csv"

# Compare against the reproduction (read from results/), paired by seed.
python make_report.py --results "$OUT" results --figures figures/improvement \
       --no_checks --baseline NeuralBandit2 \
       --title "MC-dropout improvement vs. the reproduced NeuralBandit" \
       --plot Banditron LinUCB NeuralBandit2 MCDropoutTS Abl-FixedGamma Abl-AdaptiveGamma
