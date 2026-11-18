# NeuralBandit++ — results report

## Stationary

![](../figures/stationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|
| Random | 3 | 1,967,764 ± 1,319 | 2,142,764 ± 1,319 | 357,236 ± 1,319 | 14.4 ± 0.1% | 0.855 ± 0.008 | n/a | +1,442,119 (p=0.000) |
| Banditron | 3 | 897,482 ± 4,301 | 1,072,482 ± 4,301 | 1,427,518 ± 4,301 | 58.7 ± 2.2% | 0.413 ± 0.049 | n/a | +371,838 (p=0.000) |
| LinUCB | 3 | 525,644 ± 1,304 | 700,644 ± 1,304 | 1,799,356 ± 1,304 | 72.0 ± 0.3% | 0.280 ± 0.015 | 10,000 ± 0 | — |
| CTS | 3 | 527,233 ± 1,216 | 702,233 ± 1,216 | 1,797,767 ± 1,216 | 71.9 ± 0.2% | 0.280 ± 0.017 | 10,000 ± 0 | +1,589 (p=0.103) |
| NeuralBandit2 | 3 | 607,488 ± 42,782 | 782,488 ± 42,782 | 1,717,512 ± 42,782 | 70.5 ± 1.4% | 0.296 ± 0.022 | 68,230 ± 77,059 | +81,844 (p=0.014) |
| NeuralBandit3 | 3 | 1,595,609 ± 1,379,340 | 1,770,609 ± 1,379,340 | 729,391 ± 1,379,340 | 29.4 ± 55.3% | 0.707 ± 0.557 | n/a | +1,069,965 (p=0.079) |

## Nonstationary

![](../figures/nonstationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Recovery after drift 1 | Recovery after drift 2 | Recovery after drift 3 | Recovery after drift 4 | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 3 | 1,968,037 ± 1,451 | 2,143,037 ± 1,451 | 356,963 ± 1,451 | 14.2 ± 0.1% | 0.858 ± 0.004 | n/a | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | 10,000 ± 0 | +709,625 (p=0.002) |
| Banditron | 3 | 1,007,471 ± 22,759 | 1,182,471 ± 22,759 | 1,317,529 ± 22,759 | 56.7 ± 2.3% | 0.432 ± 0.040 | n/a | 104,134 ± 101,835 | 136,594 ± 108,144 | 86,715 ± 25,713 | 161,585 ± 392,562 | -250,941 (p=0.016) |
| LinUCB | 3 | 1,258,412 ± 147,929 | 1,433,412 ± 147,929 | 1,066,588 ± 147,929 | 53.6 ± 20.8% | 0.447 ± 0.238 | 10,000 ± 0 | never | 266,993 ± 345,758 | 300,176 ± 523,667 | never | — |
| CTS | 3 | 1,281,513 ± 132,492 | 1,456,513 ± 132,492 | 1,043,487 ± 132,492 | 48.4 ± 23.5% | 0.502 ± 0.253 | 10,000 ± 0 | 413,895 | 394,485 ± 204,757 | 263,039 ± 690,442 | 346,508 | +23,101 (p=0.755) |
| NeuralBandit2 | 3 | 780,404 ± 15,450 | 955,404 ± 15,450 | 1,544,596 ± 15,450 | 64.7 ± 2.2% | 0.345 ± 0.013 | 68,230 ± 77,059 | 206,446 ± 1,655,015 | 120,330 ± 78,888 | 168,899 ± 181,708 | 151,447 ± 224,148 | -478,008 (p=0.006) |
| NeuralBandit3 | 3 | 1,942,526 ± 311,369 | 2,117,526 ± 311,369 | 382,474 ± 311,369 | 4.4 ± 6.9% | 0.949 ± 0.059 | n/a | never | 56,638 ± 429,590 | 10,000 | never | +684,114 (p=0.004) |

## Reproduction check (paper's Figure 1 claims)

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2 regret < LinUCB | **FAIL** | 607,488 vs 525,644 |
| S2 | NeuralBandit2 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 58.7% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3 accuracy ≈ paper 73% | **FAIL** | ours 29.4% |
| S5 | NeuralBandit2 accuracy ≈ paper 76% | **FAIL** | ours 70.5% |
| S6 | Random regret ≈ Figure 1 (~2,000k) | **PASS** | ours 1,968k |
| S6 | Banditron regret ≈ Figure 1 (~945k) | **PASS** | ours 897k |
| S6 | LinUCB regret ≈ Figure 1 (~545k) | **PASS** | ours 526k |
| S6 | CTS regret ≈ Figure 1 (~545k) | **PASS** | ours 527k |
| S6 | NeuralBandit2 regret ≈ Figure 1 (~460k) | **FAIL** | ours 607k |
| S6 | NeuralBandit3 regret ≈ Figure 1 (~545k) | **FAIL** | ours 1,596k |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 945,315, LinUCB 1,292,052, CTS 1,314,750 |
| N2 | NeuralBandit2 and NeuralBandit3 < Banditron | **FAIL** | NeuralBandit2 780,404, NeuralBandit3 1,942,526, Banditron 1,007,471 |
| N3 | NeuralBandit3 < NeuralBandit2 | **FAIL** | 1,942,526 vs 780,404 |
| N4 | Random regret ≈ Figure 1 (~1,970k) | **PASS** | ours 1,968k |
| N4 | Banditron regret ≈ Figure 1 (~1,070k) | **PASS** | ours 1,007k |
| N4 | LinUCB regret ≈ Figure 1 (~1,490k) | **FAIL** | ours 1,258k |
| N4 | CTS regret ≈ Figure 1 (~1,570k) | **FAIL** | ours 1,282k |
| N4 | NeuralBandit2 regret ≈ Figure 1 (~765k) | **PASS** | ours 780k |
| N4 | NeuralBandit3 regret ≈ Figure 1 (~665k) | **FAIL** | ours 1,943k |

## Cost: inference, training, latency, memory

| Method | Inference µs/round | Training µs/round | Latency p50 µs | Latency p95 µs | Rounds/s | Parameters | Model memory KB | Peak alloc. KB |
|---|---|---|---|---|---|---|---|---|
| Random | 4 | 1 | 5 | 5 | 115,544 | 0 | 0 | 1 |
| Banditron | 24 | 5 | 26 | 40 | 30,408 | 658 | 5 | 2 |
| LinUCB | 30 | 45 | 70 | 106 | 12,469 | 63,168 | 494 | 199 |
| CTS | 38 | 48 | 77 | 127 | 10,967 | 63,168 | 494 | 199 |
| NeuralBandit2 | 386 | 141 | 517 | 660 | 1,870 | 361,095 | 7,888 | 1,152 |
| NeuralBandit3 | 551 | 133 | 699 | 832 | 1,448 | 361,095 | 7,889 | 1,153 |
