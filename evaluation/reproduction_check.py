"""
evaluation/reproduction_check.py -- "Did we reproduce the paper?" as PASS/FAIL.

The professor's criterion: compare CUMULATIVE REGRET as in Figure 1, and the
neural method has to do better than LinUCB.  This file turns each claim the
paper makes about Figure 1 (Section 5) into a test that can pass or fail:

Stationary data
  S1  NeuralBandit2 has lower cumulative regret than LinUCB   (professor's test)
  S2  NeuralBandit2 has the lowest cumulative regret of all methods
  S3  Banditron has the highest cumulative regret
  S4  LinUCB and CTS perform alike (last-100k accuracy within 2 points)
  S5  each method's last-100k accuracy is within 3 points of the paper's
      (Banditron 57%, LinUCB 72%, CTS 73%, NeuralBandit3 73%, NeuralBandit2 76%)

  S6  each method's final cumulative regret is within 15% of Figure 1
      (values read off the plot; only checked for 2.5M-round runs)

Non-stationary data (classes rotate every 500,000 rounds)
  N1  after the first drift, Banditron accumulates less regret than LinUCB and CTS
  N2  NeuralBandit2 and NeuralBandit3 both have lower total regret than Banditron
  N3  NeuralBandit3 is more robust than NeuralBandit2 (lower total regret)
  N4  as S6, for the non-stationary panel of Figure 1

S2 and S3 compare the methods that appear in Figure 1 (Banditron, LinUCB,
CTS, NeuralBandit2, NeuralBandit3); NeuralBandit1 and Random are not ranked.

`variant` lets you run the same checks with, e.g., the capped versions
("+clip10" means NeuralBandit2+clip10 stands in for NeuralBandit2).
A claim whose methods were not run is reported as SKIP.
"""

import numpy as np

from evaluation.metrics import final_accuracy, regret_between, cumulative_regret

PAPER_ACC = {"Banditron": 0.57, "LinUCB": 0.72, "CTS": 0.73,
             "NeuralBandit3": 0.73, "NeuralBandit2": 0.76}

# Cumulative regret at the end of Figure 1 (2.5M rounds), read off the plot by
# eye -- approximate, hence the generous +/-15% tolerance in checks S6 / N4.
FIGURE1_T = 2_500_000
FIGURE1_REGRET = {
    "stationary":    {"Random": 2_000_000, "Banditron": 945_000, "LinUCB": 545_000,
                      "CTS": 545_000, "NeuralBandit2": 460_000, "NeuralBandit3": 545_000},
    "nonstationary": {"Random": 1_970_000, "Banditron": 1_070_000, "LinUCB": 1_490_000,
                      "CTS": 1_570_000, "NeuralBandit2": 765_000, "NeuralBandit3": 665_000},
}
FIG_TOL = 0.15


def _final_regret(R):
    return cumulative_regret(R)[:, -1].mean()


def check(stationary, nonstationary, variant=""):
    """stationary / nonstationary: dict label -> (R, drift_every)."""
    nb2, nb3 = "NeuralBandit2" + variant, "NeuralBandit3" + variant
    rows = []

    def add(cid, text, ok, detail):
        rows.append((cid, text, "SKIP" if ok is None else ("PASS" if ok else "FAIL"), detail))

    S = {k: v[0] for k, v in (stationary or {}).items()}
    N = {k: v[0] for k, v in (nonstationary or {}).items()}

    if S:
        # the methods ranked in the paper's Figure 1, neural ones in THIS variant
        pool = ["Banditron", "LinUCB", "CTS", nb2, nb3]
        reg = {k: _final_regret(S[k]) for k in pool if k in S}
        if nb2 in S and "LinUCB" in S:
            add("S1", f"{nb2} regret < LinUCB", reg[nb2] < reg["LinUCB"],
                f"{reg[nb2]:,.0f} vs {reg['LinUCB']:,.0f}")
        else:
            add("S1", f"{nb2} regret < LinUCB", None, "not run")
        if nb2 in reg:
            best = min(reg, key=reg.get)
            add("S2", f"{nb2} lowest regret", best == nb2, f"lowest = {best}")
        if "Banditron" in reg:
            worst = max(reg, key=reg.get)
            add("S3", "Banditron highest regret", worst == "Banditron", f"highest = {worst}")
        if "LinUCB" in S and "CTS" in S:
            a, b = final_accuracy(S["LinUCB"]).mean(), final_accuracy(S["CTS"]).mean()
            add("S4", "LinUCB ≈ CTS (±2 pts)", abs(a - b) <= 0.02, f"{a:.1%} vs {b:.1%}")
        for name, paper in PAPER_ACC.items():
            label = name if name in ("Banditron", "LinUCB", "CTS") else name + variant
            if label in S:
                acc = final_accuracy(S[label]).mean()
                add("S5", f"{label} accuracy ≈ paper {paper:.0%}", abs(acc - paper) <= 0.03,
                    f"ours {acc:.1%}")

        _figure_check(rows, add, "S6", S, "stationary", variant)

    if N:
        drift = next(iter(nonstationary.values()))[1]
        if all(k in N for k in ("Banditron", "LinUCB", "CTS")):
            after = {k: regret_between(N[k], drift).mean() for k in ("Banditron", "LinUCB", "CTS")}
            add("N1", "Banditron < LinUCB, CTS after drift 1",
                after["Banditron"] < min(after["LinUCB"], after["CTS"]),
                ", ".join(f"{k} {v:,.0f}" for k, v in after.items()))
        if all(k in N for k in (nb2, nb3, "Banditron")):
            r = {k: _final_regret(N[k]) for k in (nb2, nb3, "Banditron")}
            add("N2", f"{nb2} and {nb3} < Banditron",
                r[nb2] < r["Banditron"] and r[nb3] < r["Banditron"],
                ", ".join(f"{k} {v:,.0f}" for k, v in r.items()))
            add("N3", f"{nb3} < {nb2}", r[nb3] < r[nb2], f"{r[nb3]:,.0f} vs {r[nb2]:,.0f}")
        elif nb2 in N and "Banditron" in N:
            r2, rb = _final_regret(N[nb2]), _final_regret(N["Banditron"])
            add("N2", f"{nb2} < Banditron", r2 < rb, f"{r2:,.0f} vs {rb:,.0f}")
        _figure_check(rows, add, "N4", N, "nonstationary", variant)
    return rows


def _figure_check(rows, add, cid, D, panel, variant):
    for name, target in FIGURE1_REGRET[panel].items():
        label = name + variant if name.startswith("NeuralBandit") else name
        if label not in D:
            continue
        R = D[label]
        if R.shape[1] != FIGURE1_T:
            add(cid, f"{label} regret ≈ Figure 1", None, f"needs {FIGURE1_T:,}-round runs")
            continue
        ours = _final_regret(R)
        add(cid, f"{label} regret ≈ Figure 1 (~{target/1e3:,.0f}k)",
            abs(ours - target) <= FIG_TOL * target, f"ours {ours/1e3:,.0f}k")


def to_markdown(rows):
    lines = ["| ID | Claim | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | **{c}** | {d} |" for a, b, c, d in rows]
    return "\n".join(lines)
